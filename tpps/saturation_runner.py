"""Run bounded taint-saturation ATP search, Lean replay, and CommitGate submission."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tpps.adapters.lean_replay import replay_candidate, search_for_candidate
from tpps.adapters.persistent_atp import (
    build_replayed_proof_proposal,
    open_pinned_journal_gate,
    record_replayed_proof_commit,
    submit_to_commit_gate,
)
from tpps.adapters.saturation_erasure import (
    attach_replay_evidence,
    build_saturation_plan,
    erase_saturation_plan,
    load_saturation_snapshot,
    record_atp_candidate,
)
from tpps.core.plan import Plan
from tpps.core.serialization import encode_plan


def _persist_plan(plan: Plan, path: Path, lean_project: Path) -> None:
    resolved_path = path.resolve()
    resolved_root = lean_project.resolve()
    if resolved_path == resolved_root or resolved_root in resolved_path.parents:
        raise ValueError("plan artifacts must be stored outside the Lean project root")
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    resolved_path.write_text(
        json.dumps(encode_plan(plan), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Import a versioned saturation fact snapshot, validate its typed plan, "
            "search the exact Lean goal, and replay the returned trace."
        )
    )
    parser.add_argument(
        "--snapshot",
        required=True,
        type=Path,
        help=(
            "JSON input containing source.{system,revision,reference}, "
            "active_domain, and ground initial_state facts."
        ),
    )
    parser.add_argument(
        "--atp-url",
        required=True,
        help="Base URL of the Mathematics-ai-atp API, e.g. http://localhost:8000",
    )
    parser.add_argument(
        "--lean-project",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "lean_project",
        help="Pinned Lean project directory (defaults to this repository's project).",
    )
    parser.add_argument(
        "--artifact-dir",
        required=True,
        type=Path,
        help="Directory outside the Lean project where candidate and replay artifacts are saved.",
    )
    parser.add_argument(
        "--plan-output",
        type=Path,
        help="Typed-plan JSON output (defaults to a snapshot-addressed file in --artifact-dir).",
    )
    parser.add_argument("--max-depth", type=int)
    parser.add_argument("--max-nodes", type=int)
    parser.add_argument("--timeout", type=float)
    parser.add_argument("--request-timeout", type=float, default=60.0)
    parser.add_argument(
        "--commit-gate-db",
        type=Path,
        help="Persistent-atp SQLite journal; requires a live lease for --proof-id.",
    )
    parser.add_argument("--proof-id")
    parser.add_argument("--base-revision", type=int)
    parser.add_argument("--lease-id")
    parser.add_argument("--fencing-token", type=int)
    parser.add_argument("--gate-actor")
    parser.add_argument("--atp-actor")
    parser.add_argument("--replay-actor")
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    snapshot = load_saturation_snapshot(args.snapshot)
    plan = build_saturation_plan(
        snapshot,
        plan_id=f"saturation-{snapshot.snapshot_sha256[7:23]}",
    )
    if args.commit_gate_db is not None:
        required_gate_values = {
            "proof_id": args.proof_id,
            "base_revision": args.base_revision,
            "lease_id": args.lease_id,
            "fencing_token": args.fencing_token,
            "gate_actor": args.gate_actor,
            "atp_actor": args.atp_actor,
            "replay_actor": args.replay_actor,
        }
        missing_gate_values = [
            name for name, value in required_gate_values.items() if value is None
        ]
        if missing_gate_values:
            raise ValueError(
                "CommitGate submission requires: "
                + ", ".join(f"--{name.replace('_', '-')}" for name in missing_gate_values)
            )
    elif any(value is not None for value in (
        args.proof_id, args.base_revision, args.lease_id, args.fencing_token,
        args.gate_actor, args.atp_actor, args.replay_actor,
    )):
        raise ValueError("--commit-gate-db is required to submit to CommitGate")

    erasure = erase_saturation_plan(plan)
    plan.metadata["lean_goal"] = {
        "target_id": erasure.target_id,
        "proposition": erasure.goal.proposition,
        "hypotheses": list(erasure.goal.hypotheses),
        "sha256": erasure.goal.sha256,
    }
    plan_path = args.plan_output or (
        args.artifact_dir / f"{plan.id}.tpps.json"
    )
    if plan_path.resolve() == args.snapshot.resolve():
        raise ValueError("plan output must not overwrite the input snapshot")
    if plan_path.exists():
        raise FileExistsError(f"plan output already exists: {plan_path}")
    _persist_plan(plan, plan_path, args.lean_project)
    budget = {
        key: value
        for key, value in {
            "max_depth": args.max_depth,
            "max_nodes": args.max_nodes,
            "timeout": args.timeout,
        }.items()
        if value is not None
    }

    outcome = search_for_candidate(
        args.atp_url,
        erasure.goal,
        project_root=args.lean_project,
        artifact_dir=args.artifact_dir,
        budget=budget,
        request_timeout=args.request_timeout,
    )
    record_atp_candidate(
        plan,
        erasure,
        run_id=outcome.run_id,
        search_result=outcome.search_result,
        search_artifact_path=str(outcome.search_artifact_path),
        search_artifact_sha256=outcome.search_artifact_sha256,
    )
    _persist_plan(plan, plan_path, args.lean_project)
    if outcome.candidate_found:
        outcome = replay_candidate(
            erasure.goal,
            outcome,
            project_root=args.lean_project,
            artifact_dir=args.artifact_dir,
        )
        if outcome.replay_artifact is None:
            raise RuntimeError("Lean replay completed without producing an artifact")
        attach_replay_evidence(plan, erasure, outcome.replay_artifact)
        if args.commit_gate_db is not None:
            gate, store = open_pinned_journal_gate(
                args.commit_gate_db,
                args.proof_id,
            )
            proposal = build_replayed_proof_proposal(
                plan,
                outcome.replay_artifact,
                proof_id=args.proof_id,
                target_id=erasure.target_id,
                base_revision=args.base_revision,
                lease_id=args.lease_id,
                fencing_token=args.fencing_token,
                actor=args.gate_actor,
                atp_actor=args.atp_actor,
                replay_actor=args.replay_actor,
            )
            commit_result = submit_to_commit_gate(proposal, gate)
            store.verify_chain(args.proof_id)
            committed_event = next(
                (
                    (revision, event_hash)
                    for revision, event_hash, _ in store.read_chain(args.proof_id)
                    if revision == commit_result.revision
                ),
                None,
            )
            if committed_event is None or committed_event[1] != commit_result.event_hash:
                raise RuntimeError(
                    "CommitGate accepted the proposal but its journal record "
                    "could not be verified"
                )
            record_replayed_proof_commit(
                plan,
                erasure.target_id,
                commit_result,
            )
        _persist_plan(plan, plan_path, args.lean_project)

    report: dict[str, object] = {
        "plan_id": plan.id,
        "target_id": erasure.target_id,
        "plan_path": str(plan_path.resolve()),
        "source": plan.metadata["data_source"],
        "goal_sha256": erasure.goal.sha256,
        "atp": {
            "solved": outcome.candidate_found,
            "termination_reason": outcome.search_result.get("termination_reason"),
            "artifact_path": str(outcome.search_artifact_path),
            "artifact_sha256": outcome.search_artifact_sha256,
        },
        "lean_replay": None,
        "commit_gate": {
            "status": plan.metadata.get("commit_gate", {}).get(
                "status", "not-submitted"
            ),
            "revision": plan.metadata.get("commit_gate", {}).get("revision"),
            "event_hash": plan.metadata.get("commit_gate", {}).get("event_hash"),
        },
    }
    if outcome.replay_artifact is not None:
        replay = outcome.replay_artifact
        report["lean_replay"] = {
            "accepted": True,
            "evidence_target_id": erasure.target_id,
            "theorem_name": replay.theorem_name,
            "source_path": str(replay.source_path),
            "source_sha256": replay.source_sha256,
            "trace_sha256": replay.trace_sha256,
            "environment_sha256": replay.environment_sha256,
            "lean_version": replay.lean_version,
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if outcome.replayed else 2


if __name__ == "__main__":
    sys.exit(main())

