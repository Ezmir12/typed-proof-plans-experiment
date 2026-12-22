"""Unified CLI entrypoint for Typed Proof Plans."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
from typing import Sequence

from tpps.adapters.kernel import Certificate, recheck
from tpps.adapters.lean_replay import (
    replay_candidate,
    replay_tactic_trace,
    search_for_candidate,
)
from tpps.adapters.mathematics_ai_atp import LeanGoal, convert_search_result
from tpps.adapters.persistent_atp import export_plan_to_commit_gate_and_mork
from tpps.adapters.render import Register, render
from tpps.core.closure import close_plan
from tpps.core.evidence import Evidence, Formal, is_closed
from tpps.core.plan import Plan, StmtNode
from tpps.core.stmt import Shape, Stmt
from tpps.pipeline import DEFAULT_REQUIREMENT, _default_registry, _primary_target, run_pipeline
from tpps.reasoning.creative import FailureCertificate, propose_barrier


_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LEAN_PROJECT = _PACKAGE_ROOT / "lean_project"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tpps",
        description="Typed Proof Plans CLI for planning, formal replay, and journal export.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    plan_cmd = sub.add_parser(
        "plan",
        help="Run the NL-to-typed-proof-plan pipeline on a mathematical statement.",
    )
    plan_cmd.add_argument("statement", help="Natural-language theorem or claim.")
    plan_cmd.add_argument("--log-dir", default=".tpps-runs/logs", help="Directory for stage logs.")
    plan_cmd.add_argument("--atp-url", default=None, help="Optional Mathematics-ai-atp URL to dispatch open nodes.")
    plan_cmd.add_argument(
        "--lean-project",
        default=str(_DEFAULT_LEAN_PROJECT) if _DEFAULT_LEAN_PROJECT.is_dir() else "lean_project",
        help="Path to Lean 4 project root.",
    )
    plan_cmd.add_argument("--artifact-dir", default=".tpps-runs/artifacts", help="Directory for replay artifacts.")
    plan_cmd.add_argument("--commit-gate-db", default=None, help="Optional SQLite CommitGate DB path.")
    plan_cmd.add_argument("--proof-id", default=None, help="Proof ID for CommitGate export.")
    plan_cmd.add_argument("--failure-store", default=".tpps-runs/failures.jsonl", help="JSONL log for failed branches.")
    plan_cmd.add_argument("--request-timeout", type=float, default=60.0, help="ATP HTTP timeout in seconds.")

    prove_cmd = sub.add_parser(
        "prove",
        help="Search via ATP or replay tactics in Lean 4, then optionally export to CommitGate + MORK.",
    )
    prove_cmd.add_argument("proposition", help="Lean 4 proposition to check or prove.")
    prove_cmd.add_argument("--hypothesis", action="append", default=[], help="Optional Lean hypothesis.")
    prove_cmd.add_argument("--atp-url", default=None, help="Mathematics-ai-atp base URL (e.g. http://127.0.0.1:8000).")
    prove_cmd.add_argument("--tactic", action="append", default=[], help="Explicit Lean tactic step (skips ATP search).")
    prove_cmd.add_argument(
        "--lean-project",
        default=str(_DEFAULT_LEAN_PROJECT) if _DEFAULT_LEAN_PROJECT.is_dir() else "lean_project",
        help="Path to Lean 4 project root.",
    )
    prove_cmd.add_argument("--artifact-dir", default=".tpps-runs/artifacts", help="Directory for replay artifacts.")
    prove_cmd.add_argument("--commit-gate-db", default=None, help="Optional SQLite CommitGate DB path.")
    prove_cmd.add_argument("--proof-id", default=None, help="Proof ID for CommitGate export (defaults to goal hash).")
    prove_cmd.add_argument("--failure-store", default=".tpps-runs/failures.jsonl", help="JSONL log for failed branches.")
    prove_cmd.add_argument("--max-retries", type=int, default=1, help="Max computed sharper-subgoal retries on ATP failure.")
    prove_cmd.add_argument("--request-timeout", type=float, default=60.0, help="ATP HTTP timeout in seconds.")

    verify_cmd = sub.add_parser(
        "verify",
        help="Run exact fail-closed verification on a certificate JSON file.",
    )
    verify_cmd.add_argument("certificate_json", help="Path to JSON file with procedure, version, and payload.")

    return parser


def _build_tactic_trace(goal_text: str, raw_tactics: Sequence[str]) -> dict[str, object]:
    node: dict[str, object] = {}
    for step in reversed(raw_tactics):
        parts = step.strip().split()
        if not parts:
            raise SystemExit("Tactic steps must be non-empty.")
        node = {
            "goal": goal_text,
            "tactic": parts[0],
            "arguments": parts[1:],
            "subgoals": [node] if node else [],
        }
    return node


def _record_failure_and_propose(
    converted: object,
    *,
    goal_text: str,
    failure_store_path: str | Path,
) -> dict[str, object]:
    """Persist a failed search branch and compute a structured next proposal."""
    store_path = Path(failure_store_path)
    store_path.parent.mkdir(parents=True, exist_ok=True)

    prior_certs: list[FailureCertificate] = []
    if store_path.is_file():
        for line in store_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            for item in rec.get("failure_certificates", []):
                if isinstance(item, dict) and item.get("attempted_schema") and item.get("failed_condition"):
                    prior_certs.append(FailureCertificate(
                        attempted_schema=str(item["attempted_schema"]),
                        failed_condition=str(item["failed_condition"]),
                        context=str(item.get("context", "")),
                        witness_slot=str(item.get("witness_slot", "")),
                    ))

    residuals = getattr(converted, "residuals", [])
    sharper_subgoals = list(getattr(converted, "sharper_subgoals", []))
    disposition = str(getattr(converted, "disposition", "failed"))

    new_certs = [
        FailureCertificate(
            attempted_schema=r.origin_schema or disposition,
            failed_condition=r.critic_class or disposition,
            context=r.context or goal_text,
            witness_slot=r.shape.head,
        )
        for r in residuals
    ] or [
        FailureCertificate(
            attempted_schema="formal-atp",
            failed_condition=disposition,
            context=goal_text,
            witness_slot=goal_text,
        )
    ]

    entry = {
        "goal": goal_text,
        "disposition": disposition,
        "residuals": [
            {
                "goal": r.shape.head,
                "origin_schema": r.origin_schema,
                "critic_class": r.critic_class,
                "context": r.context,
            }
            for r in residuals
        ],
        "sharper_subgoals": sharper_subgoals,
        "failure_certificates": [asdict(c) for c in new_certs],
    }
    with store_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

    all_certs = prior_certs + new_certs
    primary = new_certs[0]
    matching = [
        c for c in all_certs
        if c.attempted_schema == primary.attempted_schema
        and c.failed_condition == primary.failed_condition
    ]
    barrier = propose_barrier(matching) if len(matching) >= 2 else None

    critic_actions = {
        "overstrong target": "split or weaken target to sharper subgoals",
        "missing lemma": "introduce intermediate lemma for open residual",
        "bad decomposition": "switch decomposition schema on open residual",
        "impossible branch": "prune branch and check counter-evidence",
        "representation mismatch": "insert representation cast / equivalence lemma",
        "auxiliary-construction request": "construct auxiliary witness or helper function",
        "missing library entry": "generalize and induce reusable schema",
    }
    next_proposal: dict[str, object] = {
        "action": critic_actions.get(primary.failed_condition, "refine open residual"),
        "candidate_subgoals": sharper_subgoals,
        "failure_store": str(store_path),
    }
    if barrier is not None:
        next_proposal["barrier_conjecture"] = {
            "head": barrier.shape.head,
            "witness_slot": barrier.witness_slot,
            "supporting_failures": len(barrier.supporting_certificates),
        }
    return next_proposal


def _cmd_plan(args: argparse.Namespace) -> int:
    result = run_pipeline(args.statement, log_dir=args.log_dir)
    summary: dict[str, object] = {
        "run_id": result.run_id,
        "accepted": result.accepted,
        "target_closed": result.target_closed,
        "open_nodes": sorted(result.open_nodes),
        "refuted": sorted(result.refuted),
        "inconsistent": sorted(result.inconsistent),
        "diagnostics": list(result.diagnostics),
        "log_path": result.log_path,
    }
    if result.plan is not None and result.plan.stmts:
        if args.atp_url and result.open_nodes:
            artifact_dir = Path(args.artifact_dir)
            artifact_dir.mkdir(parents=True, exist_ok=True)
            dispatched: list[dict[str, object]] = []
            for nid in sorted(result.open_nodes):
                node = result.plan.stmts.get(nid)
                if node is None:
                    continue
                goal = LeanGoal(node.stmt.shape.head)
                outcome = search_for_candidate(
                    args.atp_url,
                    goal,
                    project_root=args.lean_project,
                    artifact_dir=artifact_dir,
                    request_timeout=args.request_timeout,
                )
                if outcome.search_result.get("solved"):
                    replayed = replay_candidate(
                        goal,
                        outcome,
                        project_root=args.lean_project,
                        artifact_dir=artifact_dir,
                    )
                    assert replayed.replay_artifact is not None
                    node.evidence = Evidence(
                        formal=Formal.KERNEL,
                        env_hash=replayed.replay_artifact.environment_sha256,
                    )
                    dispatched.append({
                        "node_id": nid,
                        "solved": True,
                        "environment_sha256": replayed.replay_artifact.environment_sha256,
                    })
                else:
                    converted = convert_search_result(
                        {**outcome.search_result, "goal": goal.proposition},
                        plan_id=result.plan.id,
                    )
                    next_proposal = _record_failure_and_propose(
                        converted,
                        goal_text=goal.proposition,
                        failure_store_path=args.failure_store,
                    )
                    dispatched.append({
                        "node_id": nid,
                        "solved": False,
                        "disposition": converted.disposition,
                        "residuals": [
                            {
                                "goal": r.shape.head,
                                "origin_schema": r.origin_schema,
                                "critic_class": r.critic_class,
                            }
                            for r in converted.residuals
                        ],
                        "sharper_subgoals": converted.sharper_subgoals,
                        "next_proposal": next_proposal,
                    })
            summary["atp_dispatch"] = dispatched
            closure = close_plan(result.plan, _default_registry())
            target_id = _primary_target(result.plan)
            target_ev = closure.evidence.get(target_id, Evidence())
            summary["target_closed"] = is_closed(target_ev, DEFAULT_REQUIREMENT) and target_id not in closure.inconsistent
            summary["open_nodes"] = sorted(closure.open_nodes)
        target_id = _primary_target(result.plan)
        summary["rendered"] = render(
            result.plan, target_id, DEFAULT_REQUIREMENT, Register.ANNOTATED
        )
    if args.commit_gate_db and result.plan is not None:
        if result.accepted and result.plan.stmts:
            target_id = _primary_target(result.plan)
            exported = export_plan_to_commit_gate_and_mork(
                result.plan,
                database_path=args.commit_gate_db,
                proof_id=args.proof_id or result.plan.id,
                target_id=target_id,
            )
            summary["commit_gate"] = {
                "revision": exported["revision"],
                "event_hash": exported["event_hash"],
                "mork_commands_count": len(exported["mork_commands"]),
            }
        else:
            summary["commit_gate"] = {"skipped": "plan not accepted"}
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_prove(args: argparse.Namespace) -> int:
    goal = LeanGoal(args.proposition, tuple(args.hypothesis))
    proof_id = args.proof_id or f"proof-{goal.sha256.removeprefix('sha256:')[:12]}"
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    if args.tactic:
        replayed_goal = goal
        artifact = replay_tactic_trace(
            replayed_goal,
            _build_tactic_trace(replayed_goal.proposition, args.tactic),
            project_root=args.lean_project,
            artifact_dir=artifact_dir,
        )
        env_hash = artifact.environment_sha256
        sorry_detected = artifact.sorry_detected
        source_path = str(artifact.source_path)
        verified_evidence = artifact.to_evidence()
    elif args.atp_url:
        current_goal = goal
        attempts: list[dict[str, object]] = []
        outcome = search_for_candidate(
            args.atp_url,
            current_goal,
            project_root=args.lean_project,
            artifact_dir=artifact_dir,
            request_timeout=args.request_timeout,
        )
        retries_left = max(0, int(args.max_retries))
        last_proposal: dict[str, object] | None = None
        while not outcome.search_result.get("solved"):
            converted = convert_search_result(
                {**outcome.search_result, "goal": current_goal.proposition},
                plan_id=proof_id,
            )
            last_proposal = _record_failure_and_propose(
                converted,
                goal_text=current_goal.proposition,
                failure_store_path=args.failure_store,
            )
            attempts.append({
                "goal": current_goal.proposition,
                "disposition": converted.disposition,
                "residuals": [
                    {
                        "goal": r.shape.head,
                        "origin_schema": r.origin_schema,
                        "critic_class": r.critic_class,
                    }
                    for r in converted.residuals
                ],
                "sharper_subgoals": converted.sharper_subgoals,
            })
            next_subgoal = next(
                (s for s in converted.sharper_subgoals if s and s != current_goal.proposition),
                None,
            )
            if retries_left <= 0 or next_subgoal is None:
                print(json.dumps({
                    "solved": False,
                    "disposition": converted.disposition,
                    "residuals": attempts[-1]["residuals"],
                    "sharper_subgoals": converted.sharper_subgoals,
                    "next_proposal": last_proposal,
                    "attempts": attempts,
                }, indent=2))
                return 1
            retries_left -= 1
            current_goal = LeanGoal(next_subgoal, tuple(args.hypothesis))
            outcome = search_for_candidate(
                args.atp_url,
                current_goal,
                project_root=args.lean_project,
                artifact_dir=artifact_dir,
                request_timeout=args.request_timeout,
            )
        replayed_goal = current_goal
        outcome = replay_candidate(
            replayed_goal,
            outcome,
            project_root=args.lean_project,
            artifact_dir=artifact_dir,
        )
        assert outcome.replay_artifact is not None
        env_hash = outcome.replay_artifact.environment_sha256
        sorry_detected = outcome.replay_artifact.sorry_detected
        source_path = str(outcome.replay_artifact.source_path)
        verified_evidence = outcome.replay_artifact.to_evidence()
    else:
        raise SystemExit("Either --atp-url or at least one --tactic must be provided.")

    original_goal_proved = (replayed_goal == goal)
    effective_proof_id = (
        proof_id
        if original_goal_proved
        else f"proof-{replayed_goal.sha256.removeprefix('sha256:')[:12]}"
    )
    plan = Plan(effective_proof_id)
    plan.add_stmt(StmtNode(
        "goal",
        Stmt(shape=Shape(replayed_goal.proposition, sort="Prop")),
        evidence=verified_evidence,
    ))
    output: dict[str, object] = {
        "solved": original_goal_proved,
        "proof_id": effective_proof_id,
        "proved_goal": replayed_goal.proposition,
        "sorry_detected": sorry_detected,
        "environment_sha256": env_hash,
        "lean_source": source_path,
    }
    if not original_goal_proved:
        output["original_goal"] = goal.proposition
        output["proved_subgoal"] = replayed_goal.proposition
    if args.commit_gate_db:
        exported = export_plan_to_commit_gate_and_mork(
            plan,
            database_path=args.commit_gate_db,
            proof_id=effective_proof_id,
            target_id="goal",
        )
        output["commit_gate"] = {
            "revision": exported["revision"],
            "event_hash": exported["event_hash"],
            "mork_commands_count": len(exported["mork_commands"]),
        }
    print(json.dumps(output, indent=2))
    return 0 if original_goal_proved else 1


def _cmd_verify(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.certificate_json).read_text(encoding="utf-8"))
    cert = Certificate(
        procedure=str(data["procedure"]),
        payload=dict(data["payload"]),
        version=str(data.get("verifier_version", data.get("version", "v1"))),
    )
    ok = recheck(cert)
    print(json.dumps({"procedure": cert.procedure, "verified": ok}, indent=2))
    return 0 if ok else 1


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "plan":
        return _cmd_plan(args)
    if args.command == "prove":
        return _cmd_prove(args)
    if args.command == "verify":
        return _cmd_verify(args)
    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())

