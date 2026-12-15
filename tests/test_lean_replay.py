"""Tests for bounded saturation erasure, Lean replay, and CommitGate persistence."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
from commit_gate.store import JournalStore

from tpps.adapters.lean_replay import LeanReplayError, replay_tactic_trace
from tpps.adapters.mathematics_ai_atp import LeanGoal, search_with_mathematics_ai_atp
from tpps.adapters.persistent_atp import (
    CommitGateRejectionError,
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
from tpps.core.evidence import Formal
from tpps.core.plan import Layer
from tpps.saturation_runner import main as runner_main


LEAN_PROJECT = Path(__file__).resolve().parents[1] / "lean_project"


def _write_snapshot(path: Path) -> Path:
    path.write_text(
        json.dumps({
            "source": {
                "system": "persistent-atp",
                "revision": "rev-1",
                "reference": "proof-1",
            },
            "active_domain": ["p1", "c1", "c2", "refuted"],
            "initial_state": [
                {"head": "ClaimStatus", "args": ["p1", "c1", "refuted"]},
                {"head": "DependsOn", "args": ["p1", "c2", "c1"]},
            ],
        }),
        encoding="utf-8",
    )
    return path


def _fake_lean_run(stdout: str = "'tpps_replayed_candidate' does not depend on any axioms\n"):
    def _runner(cmd, **_kwargs):
        if "--version" in cmd:
            return subprocess.CompletedProcess(
                cmd, 0,
                stdout="Lean (version 4.15.0, x86_64-unknown-linux-gnu, commit abc)\n",
                stderr="",
            )
        return subprocess.CompletedProcess(cmd, 0, stdout=stdout, stderr="")

    return _runner


def test_bounded_saturation_erasure_leaves_general_termination_unproved(tmp_path: Path):
    snap = load_saturation_snapshot(_write_snapshot(tmp_path / "snap.json"))
    plan = build_saturation_plan(snap, plan_id="saturation-1")
    erasure = erase_saturation_plan(plan)

    assert erasure.target_id == "saturation-target"
    assert plan.stmts["termination-target"].layer is Layer.SPECULATIVE
    assert plan.metadata["general_termination_claim"]["status"] == "unproved"
    assert len(erasure.encoded_states) == 2
    assert "sameFacts" in erasure.goal.proposition


def test_snapshot_rejects_missing_domain_constant(tmp_path: Path):
    bad = tmp_path / "bad.json"
    bad.write_text(
        json.dumps({
            "source": {"system": "persistent-atp", "revision": "1", "reference": "p"},
            "active_domain": ["p1", "c1", "refuted"],
            "initial_state": [
                {"head": "ClaimStatus", "args": ["p1", "c1", "refuted"]},
                {"head": "DependsOn", "args": ["p1", "c2", "c1"]},
            ],
        }),
        encoding="utf-8",
    )
    snap = load_saturation_snapshot(bad)
    with pytest.raises(ValueError, match="initial_state constants not in active_domain|active_domain|conditions"):
        build_saturation_plan(snap, plan_id="saturation-invalid")


def test_lean_replay_rejects_toolchain_mismatch_and_sorry(tmp_path: Path):
    goal = LeanGoal("1 + 1 = 2")
    trace = {"goal": goal.proposition, "tactic": "norm_num", "arguments": [], "subgoals": []}

    with patch("shutil.which", return_value="/usr/bin/lean"):
        with patch(
            "subprocess.run",
            return_value=subprocess.CompletedProcess(["lean"], 0, stdout="Lean (version 4.14.0)\n", stderr=""),
        ):
            with pytest.raises(LeanReplayError, match="does not match lean-toolchain"):
                replay_tactic_trace(
                    goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "out",
                )

        with patch(
            "subprocess.run",
            side_effect=_fake_lean_run("'tpps_replayed_candidate' depends on axioms: [sorryAx]\n"),
        ):
            with pytest.raises(LeanReplayError, match="disallowed axioms"):
                replay_tactic_trace(
                    goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "out2",
                )

        with patch(
            "subprocess.run",
            side_effect=_fake_lean_run("'tpps_replayed_candidate' depends on axioms: [Lean.ofReduceBool]\n"),
        ):
            with pytest.raises(LeanReplayError, match="Lean.ofReduceBool"):
                replay_tactic_trace(
                    goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "out3",
                )

        with patch("subprocess.run", side_effect=_fake_lean_run()), pytest.raises(ValueError, match="printable ASCII"):
            replay_tactic_trace(
                goal,
                {"goal": goal.proposition, "tactic": "exact", "arguments": ["h\u2028--"], "subgoals": []},
                project_root=LEAN_PROJECT,
                artifact_dir=tmp_path / "out4",
            )


def test_lean_replay_environment_digest_ignores_machine_env_vars(tmp_path: Path, monkeypatch):
    goal = LeanGoal("1 + 1 = 2")
    trace = {"goal": goal.proposition, "tactic": "norm_num", "arguments": [], "subgoals": []}

    with patch("shutil.which", return_value="/usr/bin/lean"), patch("subprocess.run", side_effect=_fake_lean_run()):
        monkeypatch.setenv("HOME", "/tmp/home-a")
        monkeypatch.setenv("TMPDIR", "/tmp/tmp-a")
        first = replay_tactic_trace(
            goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "a",
        )
        monkeypatch.setenv("HOME", "/tmp/home-b")
        monkeypatch.setenv("TMPDIR", "/tmp/tmp-b")
        second = replay_tactic_trace(
            goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "b",
        )

    assert first.environment_sha256 == second.environment_sha256

    with pytest.raises(ValueError, match="outside the Lean project root"):
        replay_tactic_trace(
            goal, trace, project_root=LEAN_PROJECT, artifact_dir=LEAN_PROJECT / "artifacts",
        )


def test_attach_replay_evidence_rejects_tampered_source(tmp_path: Path):
    snap = load_saturation_snapshot(_write_snapshot(tmp_path / "snap.json"))
    plan = build_saturation_plan(snap, plan_id="saturation-tamper")
    erasure = erase_saturation_plan(plan)
    trace = {"goal": erasure.goal.proposition, "tactic": "decide", "arguments": [], "subgoals": []}

    search_art = tmp_path / "search.json"
    search_payload = {
        "run_id": "run-1",
        "started_at": "2026-12-10T00:00:00Z",
        "goal_sha256": erasure.goal.sha256,
        "goal": {"proposition": erasure.goal.proposition, "hypotheses": []},
        "result": {"solved": True, "termination_reason": "solved", "proof_trace": trace},
    }
    search_art.write_bytes(json.dumps(search_payload).encode("utf-8"))
    search_hash = "sha256:" + hashlib.sha256(search_art.read_bytes()).hexdigest()
    record_atp_candidate(
        plan, erasure,
        run_id="run-1",
        search_result=search_payload["result"],
        search_artifact_path=str(search_art),
        search_artifact_sha256=search_hash,
    )

    with patch("shutil.which", return_value="/usr/bin/lean"), patch("subprocess.run", side_effect=_fake_lean_run()):
        artifact = replay_tactic_trace(
            erasure.goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "artifacts",
        )

    artifact.source_path.write_text("-- tampered\n", encoding="utf-8")
    with pytest.raises(ValueError, match="source digest does not match"):
        attach_replay_evidence(plan, erasure, artifact)


def test_commit_gate_round_trip_and_stale_revision_rejection(tmp_path: Path):
    snap = load_saturation_snapshot(_write_snapshot(tmp_path / "snap.json"))
    plan = build_saturation_plan(snap, plan_id="saturation-gate")
    erasure = erase_saturation_plan(plan)
    plan.metadata["lean_goal"] = {
        "target_id": erasure.target_id,
        "proposition": erasure.goal.proposition,
        "hypotheses": list(erasure.goal.hypotheses),
        "sha256": erasure.goal.sha256,
    }
    trace = {"goal": erasure.goal.proposition, "tactic": "decide", "arguments": [], "subgoals": []}

    search_art = tmp_path / "search.json"
    search_payload = {
        "run_id": "run-1",
        "started_at": "2026-12-10T00:00:00Z",
        "goal_sha256": erasure.goal.sha256,
        "goal": {"proposition": erasure.goal.proposition, "hypotheses": []},
        "result": {"solved": True, "termination_reason": "solved", "proof_trace": trace},
    }
    search_art.write_bytes(json.dumps(search_payload).encode("utf-8"))
    search_hash = "sha256:" + hashlib.sha256(search_art.read_bytes()).hexdigest()
    record_atp_candidate(
        plan, erasure,
        run_id="run-1",
        search_result=search_payload["result"],
        search_artifact_path=str(search_art),
        search_artifact_sha256=search_hash,
    )

    with patch("shutil.which", return_value="/usr/bin/lean"), patch("subprocess.run", side_effect=_fake_lean_run()):
        artifact = replay_tactic_trace(
            erasure.goal, trace, project_root=LEAN_PROJECT, artifact_dir=tmp_path / "artifacts",
        )
    attach_replay_evidence(plan, erasure, artifact)
    assert plan.stmts[erasure.target_id].evidence.formal is Formal.KERNEL
    assert plan.stmts["termination-target"].evidence.formal is Formal.NONE

    db_path = tmp_path / "gate.sqlite"
    store = JournalStore(str(db_path))
    fencing_token = store.acquire_lease(
        "proof-1", "lease-1", actor="tpps-coord", worker_class="coordinator",
    )
    gate, reopened = open_pinned_journal_gate(db_path, "proof-1")
    proposal = build_replayed_proof_proposal(
        plan, artifact,
        proof_id="proof-1",
        target_id=erasure.target_id,
        base_revision=0,
        lease_id="lease-1",
        fencing_token=fencing_token,
        actor="tpps-coord",
        atp_actor="math-atp",
        replay_actor="lean-replay",
    )
    commit_result = submit_to_commit_gate(proposal, gate)
    assert commit_result.accepted is True
    assert commit_result.revision == 1
    assert reopened.verify_chain("proof-1") == 1

    record_replayed_proof_commit(plan, erasure.target_id, commit_result)
    assert plan.stmts[erasure.target_id].layer is Layer.COMMITTED
    assert plan.stmts["termination-target"].layer is Layer.SPECULATIVE

    with pytest.raises(CommitGateRejectionError):
        submit_to_commit_gate(proposal, gate)


def test_search_with_mathematics_ai_atp_validates_response_contract():
    class _FakeResp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    goal = LeanGoal("1 + 1 = 2")
    with patch(
        "tpps.adapters.mathematics_ai_atp.urlopen",
        return_value=_FakeResp(json.dumps({"solved": True}).encode("utf-8")),
    ):
        with pytest.raises(ValueError, match="without a structured proof_trace"):
            search_with_mathematics_ai_atp("http://localhost:8000", goal)


def test_runner_cli_end_to_end_with_commit_gate(tmp_path: Path, capsys):
    snap_path = _write_snapshot(tmp_path / "snap.json")
    artifact_dir = tmp_path / "artifacts"
    db_path = tmp_path / "gate.sqlite"
    store = JournalStore(str(db_path))
    fencing_token = store.acquire_lease(
        "proof-cli", "lease-cli", actor="tpps-coord", worker_class="coordinator",
    )

    def _fake_search(base_url: str, goal: LeanGoal, *, budget=None, timeout: float = 60.0):
        return {
            "solved": True,
            "termination_reason": "solved",
            "proof_trace": {
                "goal": goal.proposition,
                "tactic": "decide",
                "arguments": [],
                "subgoals": [],
            },
        }

    argv = [
        "tpps.saturation_runner",
        "--snapshot", str(snap_path),
        "--atp-url", "http://localhost:8000",
        "--lean-project", str(LEAN_PROJECT),
        "--artifact-dir", str(artifact_dir),
        "--commit-gate-db", str(db_path),
        "--proof-id", "proof-cli",
        "--base-revision", "0",
        "--lease-id", "lease-cli",
        "--fencing-token", str(fencing_token),
        "--gate-actor", "tpps-coord",
        "--atp-actor", "math-atp",
        "--replay-actor", "lean-replay",
    ]
    with (
        patch.object(sys, "argv", argv),
        patch("tpps.adapters.mathematics_ai_atp.search_with_mathematics_ai_atp", side_effect=_fake_search),
        patch("shutil.which", return_value="/usr/bin/lean"),
        patch("subprocess.run", side_effect=_fake_lean_run()),
    ):
        exit_code = runner_main()

    assert exit_code == 0
    output = json.loads(capsys.readouterr().out)
    assert output["lean_replay"]["accepted"] is True
    assert output["commit_gate"]["status"] == "accepted"
    assert output["commit_gate"]["revision"] == 1
    assert Path(output["plan_path"]).is_file()

