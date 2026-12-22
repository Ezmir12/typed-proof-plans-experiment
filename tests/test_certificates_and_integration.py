"""Exact boundary, rejection, and acceptance tests for kernel certificate checkers."""

from fractions import Fraction
import json
import pytest

from tpps.main import main as cli_main
from tpps.adapters.kernel import Certificate, recheck
from tpps.adapters.mathematics_ai_atp import convert_search_result
from tpps.adapters.persistent_atp import export_plan_to_commit_gate_and_mork
from tpps.core.evidence import Evidence, Formal
from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
from tpps.core.stmt import Const, Shape, Stmt, Var


def test_lpo_accepts_precedence_and_lexicographic_drop_and_rejects_inversions():
    good = Certificate(
        "lpo",
        {
            "precedence": {"f": 2, "g": 1},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
                {
                    "lhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [
                            {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                            {"kind": "Var", "name": "y"},
                        ],
                    },
                    "rhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [{"kind": "Var", "name": "x"}, {"kind": "Var", "name": "y"}],
                    },
                },
            ],
        },
        "v1",
    )
    assert recheck(good) is True

    bad_inversion = Certificate(
        "lpo",
        {
            "precedence": {"f": 1, "g": 2},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(bad_inversion) is False

    bad_float_prec = Certificate(
        "lpo",
        {
            "precedence": {"f": 2.0, "g": 1},
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(bad_float_prec) is False


def test_polyinterp_rejects_negative_quadratics_nonmonotone_and_floats():
    # x^2 - 4x + 1 is negative at x = 2 even though it is positive for large x.
    non_positive_quadratic = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0^2": 1, "0": -4, "": 1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(non_positive_quadratic) is False

    # 2x - x^2 is not monotone on N_{>=1}.
    non_monotone = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0": 2, "0^2": -1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(non_monotone) is False

    # Monotone quadratic f(x) = x^2 + x + 1 strictly dominates g(x) = x on N_{>=1}.
    valid_poly = Certificate(
        "polyinterp",
        {
            "interpretations": {
                "f": {"arity": 1, "terms": {"0^2": 1, "0": 1, "": 1}},
                "g": {"arity": 1, "terms": {"0": 1}},
            },
            "pairs": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                },
            ],
        },
        "v1",
    )
    assert recheck(valid_poly) is True


def test_domain_calculus_exact_fraction_and_r_order_check():
    # R < r must fail even when (a-b)^2 <= (R-r)^2 holds after squaring.
    inverted_radii = Certificate(
        "domain-calculus",
        {"a": [0, 0], "r": 5, "b": [0, 0], "R": 2},
        "v1",
    )
    assert recheck(inverted_radii) is False

    # Floats must be rejected.
    float_input = Certificate(
        "domain-calculus",
        {"a": [0.0, 0], "r": 1, "b": [0, 0], "R": 2},
        "v1",
    )
    assert recheck(float_input) is False

    # Exact Fraction boundary: |3/2 - 0|^2 + 0 = 9/4 <= (5/2 - 1)^2 = 9/4.
    exact_boundary = Certificate(
        "domain-calculus",
        {"a": [Fraction(3, 2), 0], "r": Fraction(1, 1), "b": [0, 0], "R": "5/2"},
        "v1",
    )
    assert recheck(exact_boundary) is True


def test_symbolic_regularity_and_asymptotics_exact_checks():
    assert recheck(Certificate("symbolic-regularity", {"order_f": 3, "order_h": 2}, "v1")) is True
    assert recheck(Certificate("symbolic-regularity", {"order_f": 1, "order_h": 2}, "v1")) is False
    assert recheck(Certificate("symbolic-regularity", {"order_f": 2.0, "order_h": 1}, "v1")) is False

    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 1, "denominator_degree": 3, "leading_a": "3/2", "leading_b": 2},
            "v1",
        )
    ) is True
    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 2, "denominator_degree": 2, "leading_a": 1, "leading_b": 1},
            "v1",
        )
    ) is False
    assert recheck(
        Certificate(
            "asymptotics",
            {"numerator_degree": 0, "denominator_degree": 2, "leading_a": 1.0, "leading_b": 1},
            "v1",
        )
    ) is False


def test_critical_pairs_detects_root_and_inner_overlaps():
    non_overlapping = Certificate(
        "critical-pairs",
        {
            "rules": [
                {
                    "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                    "rhs": {"kind": "Var", "name": "x"},
                },
                {
                    "lhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "y"}]},
                    "rhs": {"kind": "Var", "name": "y"},
                },
            ]
        },
        "v1",
    )
    assert recheck(non_overlapping) is True

    overlapping = Certificate(
        "critical-pairs",
        {
            "rules": [
                {
                    "lhs": {
                        "kind": "App",
                        "head": "f",
                        "args": [
                            {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]}
                        ],
                    },
                    "rhs": {"kind": "Var", "name": "x"},
                },
                {
                    "lhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "y"}]},
                    "rhs": {"kind": "Var", "name": "y"},
                },
            ]
        },
        "v1",
    )
    assert recheck(overlapping) is False


def test_export_multistep_plan_to_commit_gate_and_mork(tmp_path):
    plan = Plan("multistep-export")
    plan.add_stmt(
        StmtNode(
            "a1",
            Stmt(shape=Shape("Sorted", (Var("xs"),))),
            evidence=Evidence(formal=Formal.KERNEL, env_hash="lean4:sha256:0000000000000000"),
        )
    )
    plan.add_stmt(
        StmtNode(
            "s1",
            Stmt(shape=Shape("Perm", (Var("xs"), Var("ys")))),
            evidence=Evidence(formal=Formal.NONE),
        )
    )
    plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("OutputsSorted", (Const("sort"), Var("xs"), Var("ys")))),
            evidence=Evidence(formal=Formal.NONE),
        )
    )
    plan.add_inst(MethodInstance("m1", "SortSpec", ["a1", "s1"], "goal"))

    db_path = tmp_path / "gate.sqlite"
    exported = export_plan_to_commit_gate_and_mork(
        plan,
        database_path=db_path,
        proof_id="proof-export-1",
        target_id="goal",
    )

    assert exported["accepted"] is True
    assert exported["revision"] == 1
    assert exported["event_hash"]
    assert len(exported["mork_commands"]) > 0
    assert any("proof-export-1" in cmd for cmd in exported["mork_commands"])
    assert "persistent-atp:rev-1:" in plan.stmts["goal"].provenance.producing_attempt
    assert "persistent-atp:rev-1:" in plan.insts["m1"].provenance.producing_attempt


def test_convert_search_result_produces_typed_residuals_and_quarantines_pln():
    search_output = {
        "proof_id": "proof-sum-even",
        "disposition": "budget-exhausted",
        "run_id": "run-42",
        "environment_hash": "lean4:sha256:abcd",
        "root_state_id": "s0",
        "pln_annotations": [{"confidence": 0.91, "note": "heuristic"}],
        "states": [
            {"state_id": "s0", "goal_text": "Even (sum_evens n)"},
            {
                "state_id": "s1",
                "goal_text": "Even (2 * k + sum_evens k)",
                "pln_fallback": {"score": 0.77},
            },
        ],
        "tactic_edges": [
            {
                "tactic_id": "t0",
                "source_state_id": "s0",
                "produced_goal_ids": ["s1"],
                "tactic_label": "induction n",
                "executor_result": "lean-accepted",
            }
        ],
        "obstructions": [
            {
                "state_id": "s1",
                "reason": "budget-exhausted",
                "detail": "step limit reached before closing inductive case",
                "subgoal": "Even (2 * k + sum_evens k)",
            }
        ],
    }

    converted = convert_search_result(search_output)
    assert converted.disposition == "budget-exhausted"
    assert len(converted.residuals) == 1
    assert converted.residuals[0].shape.head == "Even (2 * k + sum_evens k)"
    assert converted.residuals[0].critic_class == "overstrong target"
    assert converted.sharper_subgoals == ["Even (2 * k + sum_evens k)"]
    assert len(converted.quarantined_pln) == 2
    assert "quarantined_pln" in converted.plan.metadata
    for node in converted.plan.stmts.values():
        assert node.layer is Layer.SPECULATIVE
        assert node.evidence.formal is Formal.NONE
    for inst in converted.plan.insts.values():
        assert inst.layer is Layer.SPECULATIVE


def test_cli_plan_and_prove_paths(tmp_path, monkeypatch, capsys):
    # 1. `tpps plan` with demo extractor on an open claim skips CommitGate cleanly.
    monkeypatch.setenv("TPPS_EXTRACTOR", "demo")
    rc = cli_main([
        "plan",
        "Every bounded entire function is constant.",
        "--log-dir",
        str(tmp_path / "logs"),
        "--commit-gate-db",
        str(tmp_path / "gate.sqlite"),
    ])
    assert rc == 0
    plan_out = json.loads(capsys.readouterr().out)
    assert "run_id" in plan_out
    assert plan_out["commit_gate"] == {"skipped": "plan not accepted"}

    # 2. `tpps prove` with a mocked ATP failure returns structured TypedResidual JSON.
    from tpps.adapters.lean_replay import ProofSearchOutcome

    def _fake_search(*args, **kwargs):
        return ProofSearchOutcome(
            run_id="r-fail",
            goal_sha256="sha256:0000",
            search_started_at="2026-01-01T00:00:00Z",
            search_completed_at="2026-01-01T00:00:01Z",
            search_result={
                "solved": False,
                "disposition": "budget-exhausted",
                "obstructions": [
                    {
                        "state_id": "s0",
                        "reason": "budget-exhausted",
                        "subgoal": "Nat.add n 0 = n",
                    }
                ],
            },
            search_artifact_path=tmp_path / "search.json",
            search_artifact_sha256="sha256:1111",
            replay_artifact=None,
        )

    monkeypatch.setattr("tpps.main.search_for_candidate", _fake_search)
    failure_store = tmp_path / "failures.jsonl"
    rc_fail = cli_main([
        "prove",
        "∀ n : Nat, n + 0 = n",
        "--atp-url",
        "http://127.0.0.1:8000",
        "--artifact-dir",
        str(tmp_path / "artifacts"),
        "--failure-store",
        str(failure_store),
        "--max-retries",
        "0",
    ])
    assert rc_fail == 1
    fail_out = json.loads(capsys.readouterr().out)
    assert fail_out["solved"] is False
    assert fail_out["disposition"] == "budget-exhausted"
    assert fail_out["residuals"][0]["critic_class"] == "overstrong target"
    assert fail_out["sharper_subgoals"] == ["Nat.add n 0 = n"]
    assert fail_out["next_proposal"]["action"] == "split or weaken target to sharper subgoals"
    assert failure_store.is_file()

    # Second matching failure triggers BarrierConjecture from persisted FailureCertificates,
    # and --max-retries 1 automatically retries the sharper subgoal.
    call_goals: list[str] = []

    def _fake_search_retry(base_url, goal, **kwargs):
        call_goals.append(goal.proposition)
        if len(call_goals) == 1:
            return _fake_search(base_url, goal, **kwargs)
        return ProofSearchOutcome(
            run_id="r-retry-ok",
            goal_sha256="sha256:0000",
            search_started_at="2026-01-01T00:00:00Z",
            search_completed_at="2026-01-01T00:00:01Z",
            search_result={"solved": True, "proof_trace": {"tactics": ["simp"]}},
            search_artifact_path=tmp_path / "search-retry.json",
            search_artifact_sha256="sha256:3333",
            replay_artifact=None,
        )

    monkeypatch.setattr("tpps.main.search_for_candidate", _fake_search_retry)
    monkeypatch.setattr(
        "tpps.main.replay_candidate",
        lambda goal, outcome, **kwargs: _fake_replay_candidate_fn(outcome),
    )

    from dataclasses import replace as _dc_replace
    from tpps.adapters.lean_replay import _REPLAY_VERIFICATION_KEY as _KEY, LeanReplayArtifact as _Art

    def _fake_replay_candidate_fn(outcome):
        import hashlib
        src = tmp_path / "retry.lean"
        src.write_text("theorem tpps_replayed_candidate : Nat.add n 0 = n := by\n  simp\n")
        art = _Art(
            theorem_name="tpps_replayed_candidate",
            source_path=src,
            source_sha256="sha256:" + hashlib.sha256(src.read_bytes()).hexdigest(),
            goal_sha256="sha256:" + "b" * 64,
            trace_sha256="sha256:" + "c" * 64,
            environment_sha256="sha256:" + "d" * 64,
            lean_version="Lean (version 4.14.0)",
            replayed_at="2026-01-01T00:00:00Z",
            sorry_detected=False,
            stdout="",
            _verification_key=_KEY,
        )
        return _dc_replace(outcome, replay_artifact=art)

    rc_retry = cli_main([
        "prove",
        "∀ n : Nat, n + 0 = n",
        "--atp-url",
        "http://127.0.0.1:8000",
        "--artifact-dir",
        str(tmp_path / "artifacts"),
        "--failure-store",
        str(failure_store),
        "--max-retries",
        "1",
    ])
    assert rc_retry == 1
    assert call_goals == ["∀ n : Nat, n + 0 = n", "Nat.add n 0 = n"]
    assert len(failure_store.read_text().splitlines()) == 2
    retry_out = json.loads(capsys.readouterr().out)
    assert retry_out["solved"] is False
    assert retry_out["original_goal"] == "∀ n : Nat, n + 0 = n"
    assert retry_out["proved_subgoal"] == "Nat.add n 0 = n"

    # 3. `tpps prove --tactic ... --commit-gate-db ...` commits & projects to MORK.
    from tpps.adapters.lean_replay import _REPLAY_VERIFICATION_KEY, LeanReplayArtifact

    def _fake_replay(*args, **kwargs):
        import hashlib
        src = tmp_path / "replayed.lean"
        src.write_text("theorem tpps_replayed_candidate : ∀ n : Nat, n + 0 = n := by\n  simp\n")
        return LeanReplayArtifact(
            theorem_name="tpps_replayed_candidate",
            source_path=src,
            source_sha256="sha256:" + hashlib.sha256(src.read_bytes()).hexdigest(),
            goal_sha256="sha256:" + "b" * 64,
            trace_sha256="sha256:" + "c" * 64,
            environment_sha256="sha256:" + "d" * 64,
            lean_version="Lean (version 4.14.0)",
            replayed_at="2026-01-01T00:00:00Z",
            sorry_detected=False,
            stdout="",
            _verification_key=_REPLAY_VERIFICATION_KEY,
        )

    monkeypatch.setattr("tpps.main.replay_tactic_trace", _fake_replay)
    rc_ok = cli_main([
        "prove",
        "∀ n : Nat, n + 0 = n",
        "--tactic",
        "simp",
        "--artifact-dir",
        str(tmp_path / "artifacts"),
        "--commit-gate-db",
        str(tmp_path / "gate.sqlite"),
    ])
    assert rc_ok == 0
    ok_out = json.loads(capsys.readouterr().out)
    assert ok_out["solved"] is True
    assert ok_out["sorry_detected"] is False
    assert ok_out["commit_gate"]["revision"] == 1
    assert ok_out["commit_gate"]["mork_commands_count"] > 0

    # 4. `tpps plan --atp-url ...` dispatches open nodes to ATP and replays on success.
    def _fake_search_solved(*args, **kwargs):
        return ProofSearchOutcome(
            run_id="r-ok",
            goal_sha256="sha256:0000",
            search_started_at="2026-01-01T00:00:00Z",
            search_completed_at="2026-01-01T00:00:01Z",
            search_result={"solved": True, "proof_trace": {"tactics": ["simp"]}},
            search_artifact_path=tmp_path / "search-ok.json",
            search_artifact_sha256="sha256:2222",
            replay_artifact=None,
        )

    def _fake_replay_candidate(goal, outcome, **kwargs):
        from dataclasses import replace
        return replace(outcome, replay_artifact=_fake_replay())

    monkeypatch.setattr("tpps.main.search_for_candidate", _fake_search_solved)
    monkeypatch.setattr("tpps.main.replay_candidate", _fake_replay_candidate)
    rc_dispatch = cli_main([
        "plan",
        "Every bounded entire function is constant.",
        "--log-dir",
        str(tmp_path / "logs-dispatch"),
        "--atp-url",
        "http://127.0.0.1:8000",
        "--artifact-dir",
        str(tmp_path / "artifacts"),
    ])
    assert rc_dispatch == 0
    dispatch_out = json.loads(capsys.readouterr().out)
    assert "atp_dispatch" in dispatch_out
    assert any(item["solved"] is True for item in dispatch_out["atp_dispatch"])

    # 5. `tpps verify` checks exact certificates fail-closed.
    cert_path = tmp_path / "cert.json"
    cert_path.write_text(json.dumps({
        "procedure": "domain-calculus",
        "verifier_version": "v1",
        "payload": {"a": [0, 0], "r": 1, "b": [0, 0], "R": 2},
    }))
    assert cli_main(["verify", str(cert_path)]) == 0
    assert json.loads(capsys.readouterr().out)["verified"] is True


def test_gate_export_distinguishes_kernel_vs_sketched_and_rejects_mock_kernel(tmp_path):
    kernel_plan = Plan("kernel-plan")
    kernel_plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("G")),
            evidence=Evidence(formal=Formal.KERNEL, env_hash="sha256:" + "a" * 64),
        )
    )
    sketched_plan = Plan("kernel-plan")
    sketched_plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("G")),
            evidence=Evidence(formal=Formal.SKETCHED),
        )
    )
    res_kernel = export_plan_to_commit_gate_and_mork(
        kernel_plan,
        database_path=tmp_path / "kernel.sqlite",
        proof_id="proof-cmp",
        target_id="goal",
    )
    res_sketched = export_plan_to_commit_gate_and_mork(
        sketched_plan,
        database_path=tmp_path / "sketched.sqlite",
        proof_id="proof-cmp",
        target_id="goal",
    )
    assert res_kernel["mork_commands"] != res_sketched["mork_commands"]
    assert any("KERNEL" in cmd for cmd in res_kernel["mork_commands"])
    assert any("SKETCHED" in cmd for cmd in res_sketched["mork_commands"])

    forged_plan = Plan("forged-plan")
    forged_plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("G")),
            evidence=Evidence(formal=Formal.KERNEL, env_hash="mock-env-0000"),
        )
    )
    with pytest.raises(ValueError, match="verified environment hash"):
        export_plan_to_commit_gate_and_mork(
            forged_plan,
            database_path=tmp_path / "forged.sqlite",
            proof_id="proof-forged",
            target_id="goal",
        )


def test_gate_export_includes_evidence_on_speculative_hypothesis(tmp_path):
    plan = Plan("spec-hyp-plan")
    plan.add_stmt(
        StmtNode(
            "hyp",
            Stmt(shape=Shape("AuxBound")),
            layer=Layer.SPECULATIVE,
            evidence=Evidence(formal=Formal.SKETCHED, env_hash="sketch-ref"),
        )
    )
    plan.add_stmt(
        StmtNode(
            "goal",
            Stmt(shape=Shape("Target")),
            layer=Layer.COMMITTED,
            evidence=Evidence(formal=Formal.NONE),
        )
    )
    exported = export_plan_to_commit_gate_and_mork(
        plan,
        database_path=tmp_path / "spec.sqlite",
        proof_id="proof-spec-hyp",
        target_id="goal",
    )
    spec_ops = [
        op for op in exported["proposal"].ops
        if op.get("label") == "SpeculativeHypothesis"
    ]
    assert len(spec_ops) == 1
    fields = spec_ops[0]["fields"]
    assert fields["evidence_formal"] == "SKETCHED"
    assert fields["evidence_certified"] == "NONE"
    assert fields["env_hash"] == "sketch-ref"


def test_pipeline_retries_on_value_error_and_stops_when_exhausted(tmp_path):
    from tpps.adapters.extract import CandidatePlan
    from tpps.pipeline import PipelineHooks, run_pipeline

    attempts: list[str] = []

    def _always_bad_feedback(_text: str, diagnostic: str) -> CandidatePlan:
        attempts.append(diagnostic)
        raise ValueError("instance 'i1' references unknown node 'Missing'")

    hooks = PipelineHooks(
        extract_fn=lambda text: _always_bad_feedback(text, ""),
        feedback_fn=_always_bad_feedback,
    )
    with pytest.raises(ValueError, match="references unknown node 'Missing'"):
        run_pipeline("Test statement", log_dir=str(tmp_path / "logs"), hooks=hooks)
    assert len(attempts) == 3
    assert attempts[0] == ""
    assert "ValueError: instance 'i1' references unknown node 'Missing'" in attempts[1]

    # Succeeds when a later retry fixes the ValueError.
    calls = {"n": 0}

    def _recover_on_retry(_text: str, _diagnostic: str) -> CandidatePlan:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ValueError("bad node ref")
        p = Plan("recovered")
        p.add_stmt(StmtNode("g", Stmt(shape=Shape("Terminates", (Var("R"),), sort="TRS"))))
        return CandidatePlan(plan=p, nodes=[])

    hooks_ok = PipelineHooks(
        extract_fn=lambda text: _recover_on_retry(text, ""),
        feedback_fn=_recover_on_retry,
    )
    res = run_pipeline("Test statement", log_dir=str(tmp_path / "logs-ok"), hooks=hooks_ok)
    assert calls["n"] == 3  # attempt 1 (ValueError), attempt 2 (recovered), + roundtrip
    assert res.plan is not None
    assert res.plan.id == "recovered"
