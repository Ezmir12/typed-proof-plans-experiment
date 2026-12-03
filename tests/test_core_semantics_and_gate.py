"""Core semantics, structural checks, evaluation contracts, and CommitGate integration tests."""
from __future__ import annotations

import ast
import inspect
import sys
from pathlib import Path

import pytest

from tpps.adapters.kernel import KernelInterface, replay_evidence
from tpps.adapters.persistent_atp import plan_to_gate_proposal, submit_to_commit_gate
from tpps.core import typecheck as T
from tpps.core.certificates import CertificateRecord, CertificateStatus
from tpps.core.evidence import Evidence, Formal, Reviewed
from tpps.core.plan import Layer, MethodInstance, Plan, Provenance, StmtNode
from tpps.core.schema import (
    CondTag, Condition, MethodSchema, SchemaRegistry, TrustStatus,
)
from tpps.core.trust import TrustDecision
from tpps.core.sorts import RegimeOrder
from tpps.core.stmt import App, Binder, Const, Shape, Stmt, Var, apply_subst
from tpps.domains import rewriting as RW
from tpps.eval import runners as R
from tpps.examples import complex_registry, example_registry, fta_plan, plan_a
from tpps.pipeline import PipelineHooks, _aggregate_plan, run_pipeline
from tpps.reasoning.creative import anti_unify, anti_unify_shapes


def test_anti_unify_preserves_multi_hole_substitutions_and_shared_pairs():
    a = App("pair", (
        App("active", (Const("S0"),)),
        Var("I-a"),
        App("active", (Const("S0"),)),
        Binder("forall", App("P", (Const("A"),))),
    ))
    b = App("pair", (
        App("active", (Const("S1"),)),
        Var("I-b"),
        App("active", (Const("S1"),)),
        Binder("forall", App("P", (Const("B"),))),
    ))
    lgg, sa, sb = anti_unify(a, b)
    assert apply_subst(lgg, sa) == a
    assert apply_subst(lgg, sb) == b
    # Repeated identical disagreement (S0 vs S1) shares the exact same hole variable
    assert isinstance(lgg, App)
    assert lgg.args[0] == lgg.args[2]
    assert len(sa) == 3 and len(sb) == 3


def test_anti_unification_holes_do_not_capture_input_variables():
    left = Var("x")
    right = Var("?U1")
    general, left_subst, right_subst = anti_unify(left, right)
    assert general.name != "?U1"
    assert apply_subst(general, left_subst) == left
    assert apply_subst(general, right_subst) == right


def test_shape_anti_unification_rejects_unrepresentable_signatures():
    left = Shape("P", (Const("a"),), sort="Prop", regime="finite")
    right = Shape("Q", (Const("b"),), sort="Prop", regime="finite")
    with pytest.raises(ValueError, match="differing shape heads"):
        anti_unify_shapes(left, right)

    with pytest.raises(ValueError, match="differing shape sorts"):
        anti_unify_shapes(
            Shape("P", (Const("a"),), sort="Prop"),
            Shape("P", (Const("b"),), sort="Set"),
        )
    with pytest.raises(ValueError, match="differing shape regimes"):
        anti_unify_shapes(
            Shape("P", (Const("a"),), regime="finite"),
            Shape("P", (Const("b"),), regime="infinite"),
        )

    left = Shape("P", (Const("a"),), sort="Prop", regime="finite")
    right = Shape("P", (Const("b"),), sort="Prop", regime="finite")
    general, left_subst, right_subst = anti_unify_shapes(left, right)
    assert general.instantiate(left_subst) == left
    assert general.instantiate(right_subst) == right


def test_regime_order_transitivity_and_typecheck_wiring():
    order = RegimeOrder()
    order.add("entire", "C")
    order.add("C", "Dbar(0,R)")
    assert order.subsumes("entire", "Dbar(0,R)")
    assert not order.subsumes("Dbar(0,R)", "entire")
    assert "transitively" in order.explain("entire", "Dbar(0,R)")

    # Cycle safety
    order.add("Dbar(0,R)", "entire")
    assert not order.subsumes("entire", "unrelated")
    library_order = RW.sort_library().regimes
    assert not library_order.subsumes("finite-active", "one-way-delete")

    reg = SchemaRegistry(allow_fixture_schemas=True)
    reg.regimes = order
    schema = reg.register(MethodSchema(
        id="HoloBound",
        premises=[],
        conclusion=Shape("Bounded", (Var("f"),), regime="entire"),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab",
        soundness_theorem="thm",
    ))
    reg.promote(
        "HoloBound",
        decision=TrustDecision(TrustStatus.FIXTURE, "typecheck fixture"),
    )

    ok_plan = Plan("subsumed-ok")
    ok_plan.add_stmt(StmtNode("b", Stmt(shape=Shape("Bounded", (Var("g"),), regime="Dbar(0,R)"))))
    ok_plan.add_inst(MethodInstance("e", "HoloBound", [], "b"))
    assert T.check_plan(ok_plan, reg).ok

    bad_plan = Plan("unrelated-fail")
    bad_plan.add_stmt(StmtNode("b", Stmt(shape=Shape("Bounded", (Var("g"),), regime="pointwise"))))
    bad_plan.add_inst(MethodInstance("e", "HoloBound", [], "b"))
    assert not T.check_plan(bad_plan, reg).ok


def test_mm2_step_strict_pdf_7_1_semantics():
    # Partial deletion: LeaseActive removed, LeaseExpiry kept
    c_rules = RW.plan_c_rules()
    phi1 = c_rules[0]
    s0 = frozenset({
        Shape("LeaseActive", (Const("p1"), Const("m1"), Const("l1"))),
        Shape("LeaseExpiry", (Const("p1"), Const("l1"), Const("10"))),
        Shape("Now", (Const("20"),)),
    })
    s1 = RW.mm2_step(s0, phi1, {
        "p": Const("p1"), "m": Const("m1"), "l": Const("l1"),
        "t": Const("10"), "t_now": Const("20"),
    })
    assert s1 is not None
    assert Shape("LeaseActive", (Const("p1"), Const("m1"), Const("l1"))) not in s1
    assert Shape("LeaseExpiry", (Const("p1"), Const("l1"), Const("10"))) in s1
    assert Shape("MoveStatus", (Const("p1"), Const("m1"), Const("reopened"))) in s1

    # PDF §7.1: Delta-minus not in state still fires when extensional antecedents match and S' != S
    r_absent_del = RW.MM2Rule(
        id="absent-del",
        antecedents_ext=(Shape("Seed", (Var("x"),)),),
        consequents=(Shape("Out", (Var("x"),)),),
        remove_template=(Shape("NotPresent", (Var("x"),)),),
    )
    nxt = RW.mm2_step(frozenset({Shape("Seed", (Const("a"),))}), r_absent_del, {"x": Const("a")})
    assert nxt == frozenset({Shape("Seed", (Const("a"),)), Shape("Out", (Const("a"),))})
    # Idle if Out is already present and NotPresent is absent
    assert RW.mm2_step(nxt, r_absent_del, {"x": Const("a")}) is None
    absent_delete_only_rule = RW.MM2Rule(
        id="absent-delete-only",
        antecedents_ext=(Shape("Seed", (Var("x"),)),),
        remove_template=(Shape("NotPresent", (Var("x"),)),),
    )
    assert not RW.check_one_way_delete_measure(
        [absent_delete_only_rule],
        (Const("a"),),
        (Shape("Seed", (Const("a"),)),),
    )

    malformed_guard = {
        "antecedents_grounded": (None,),
        "consequents": (Shape("Out"),),
    }
    with pytest.raises(TypeError, match="grounded antecedent guard"):
        RW.mm2_step(frozenset(), malformed_guard, {})
    assert not RW.check_one_way_delete([
        RW.MM2Rule("bad-remove", (), consequents=(Shape("Out"),),
                   remove_template=(Var("unheaded"),))
    ])[0]

    repeated = RW.MM2Rule(
        id="repeated-antecedent",
        antecedents_ext=(
            Shape("Seed", (Var("x"),)),
            Shape("Seed", (Var("x"),)),
        ),
        consequents=(Shape("Out", (Var("x"),)),),
    )
    assert len(RW.match_and_step(
        frozenset({Shape("Seed", (Const("a"),))}), repeated)) == 1


def test_structural_cond_tag_s_and_plan_c_must_fail():
    reg = example_registry()
    # Plan A passes FADS
    assert T.check_plan(plan_a(), reg).ok

    # Plan C rules MUST fail FADS at no-remove, and pass OneWayDeleteSaturation
    plan_c = Plan("plan-c")
    plan_c.add_stmt(StmtNode("t", Stmt(shape=Shape(
        "Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"))))
    plan_c.add_inst(MethodInstance("e-fads", "FiniteActiveDomainSaturation", [], "t"))
    plan_c.metadata["mm2_rules"] = RW.plan_c_rules()
    plan_c.metadata["active_domain"] = (Const("S0"), Const("reopened"))
    plan_c.metadata["initial_state"] = ()
    rep = T.check_plan(plan_c, reg)
    assert not rep.ok
    assert not rep.instances[0].side_conditions_certified
    assert rep.instances[0].failed_conditions == ["no-remove"]
    assert "no-remove" in rep.diagnostic
    assert RW.diagnose_mm2_structural(RW.plan_c_rules(), ("no-remove",)) == ["no-remove"]

    plan_c_ok = Plan("plan-c-oneway")
    plan_c_ok.add_stmt(StmtNode("t", Stmt(shape=Shape(
        "Terminates", (Var("R"),), regime="one-way-delete", sort="RelSpace"))))
    plan_c_ok.add_inst(MethodInstance("e-ow", "OneWayDeleteSaturation", [], "t"))
    plan_c_ok.metadata["mm2_rules"] = RW.plan_c_rules()
    plan_c_ok.metadata["active_domain"] = (Const("S0"),)
    plan_c_ok.metadata["initial_state"] = ()
    plan_c_ok_report = T.check_plan(plan_c_ok, reg)
    assert not plan_c_ok_report.ok
    assert "lexicographic-measure" in plan_c_ok_report.instances[0].failed_conditions

    plan_c_ok.metadata["active_domain"] = (
        Const("S0"), Const("reopened"))
    plan_c_ok_report = T.check_plan(plan_c_ok, reg)
    assert plan_c_ok_report.ok, plan_c_ok_report.diagnostic

    missing_initial_state = Plan("missing-initial-state")
    missing_initial_state.add_stmt(StmtNode("t", Stmt(shape=Shape(
        "Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"))))
    missing_initial_state.add_inst(MethodInstance(
        "e-fads", "FiniteActiveDomainSaturation", [], "t"))
    missing_initial_state.metadata["mm2_rules"] = RW.plan_a_rules()
    missing_initial_state.metadata["active_domain"] = (Const("S0"),)
    assert not T.check_plan(missing_initial_state, reg).ok

    out_of_domain_state = plan_a()
    out_of_domain_state.metadata["initial_state"] = (
        Shape("Seed", (Const("outside"),)),
    )
    assert not T.check_plan(out_of_domain_state, reg).ok


def test_conditions_require_individual_structural_checks_and_verified_records():
    reg = SchemaRegistry()
    schema = MethodSchema(
        id="strict-conditions",
        premises=[],
        conclusion=Shape("Goal"),
        conditions=[
            Condition(CondTag.S, "checked"),
            Condition(CondTag.S, "unimplemented"),
            Condition(CondTag.C, "lpo-oriented"),
        ],
        checker=lambda _ctx: True,
        condition_checkers={"checked": lambda _ctx: True},
        elaborator="elab",
        soundness_theorem="sound",
    )
    reg.register(schema)
    plan = Plan("strict-conditions")
    plan.add_stmt(StmtNode("goal", Stmt(shape=Shape("Goal"))))
    plan.add_inst(MethodInstance(
        "derive", schema.id, [], "goal", certificates=["lpo-cert"]))

    candidate = CertificateRecord(
        "lpo-cert", "lpo", "lpo-checker", "1", "artifact",
        status=CertificateStatus.CANDIDATE,
    )
    report = T.check_instance(
        plan, plan.insts["derive"], reg, {"lpo-cert": candidate})
    assert not report.side_conditions_certified

    schema.conditions.pop(1)
    verified = CertificateRecord(
        "lpo-cert", "lpo", "lpo-checker", "1", "artifact",
        status=CertificateStatus.VERIFIED,
        payload={"precedence": {"f": "g"}, "status": "oriented"},
    )
    report = T.check_instance(
        plan, plan.insts["derive"], reg, {"lpo-cert": verified})
    assert not report.side_conditions_certified


def test_transforms_separated_and_no_false_kernel_trust():
    reg_rw = example_registry()
    reg_ca = complex_registry()
    for tid in ("Bypass", "Compress", "Contradiction", "FixPoint", "AuxiliaryFunction"):
        assert tid not in reg_rw.schemas
        assert tid not in reg_ca.schemas
    for reg in (reg_rw, reg_ca):
        for sid, schema in reg.schemas.items():
            assert schema.trust.status is not TrustStatus.KERNEL_VERIFIED, sid
            assert schema.trust.evidence.formal == Formal.NONE, sid

    with pytest.raises(ValueError, match="TransformRecord"):
        SchemaRegistry().register(MethodSchema(
            id="TransformSchema",
            premises=[],
            conclusion=Shape("A"),
            conditions=[],
            checker=lambda _ctx: True,
            elaborator="elab",
            soundness_theorem="sound",
            is_transform=True,
        ))

    # Mock kernel artifact must never yield Formal.KERNEL via replay_evidence
    mock_k = KernelInterface(theorems={"T": True})
    ok, art = mock_k.check_theorem("T")
    assert ok and art.is_mock
    assert replay_evidence().formal == Formal.NONE

    # FTA still cannot close: its asymptotic certificate has not been verified.
    fta = fta_plan()
    assert len(fta.transforms) == 2
    report = T.check_plan(fta, reg_ca)
    assert not report.ok
    assert not report.instances[0].side_conditions_certified


def test_aggregate_plan_and_pipeline_surface_inconsistency(tmp_path):
    reg = example_registry()
    p = plan_a()
    p.stmts["terminates"].counter_evidence = Evidence(
        formal=Formal.KERNEL, kernel_system="lean4+mathlib", env_hash="real-hash",
    )
    res = _aggregate_plan(p, reg)
    assert "terminates" in res.inconsistent

    from tpps.adapters.extract import CandidatePlan, ExtractedNode

    def fake_extract(_text: str) -> CandidatePlan:
        return CandidatePlan(
            [ExtractedNode(Shape("Terminates", (Var("R"),)), "src", 0.9, "cov", "ent")],
            p,
        )

    run_res = run_pipeline(
        "plan a",
        log_dir=tmp_path,
        hooks=PipelineHooks(extract_fn=fake_extract, registry_fn=example_registry),
    )
    assert "terminates" in run_res.inconsistent
    assert not run_res.accepted
    assert not run_res.target_closed


def test_eval_runners_have_no_canned_defaults_and_reject_empty():
    with pytest.raises(NotImplementedError):
        R.run_induction_ablation_eval()
    with pytest.raises(NotImplementedError):
        R.run_formal_closure_eval()
    with pytest.raises(NotImplementedError):
        R.run_work_reduction_eval()
    with pytest.raises(NotImplementedError):
        R.run_residual_quality_eval()
    with pytest.raises(NotImplementedError):
        R.run_all_evaluations()

    with pytest.raises(ValueError):
        R.run_extraction_fidelity_eval([])
    with pytest.raises(ValueError):
        R.run_drift_detection_eval([])
    with pytest.raises(ValueError):
        R.run_auxiliary_synthesis_eval([])
    with pytest.raises(ValueError):
        R.run_negative_transfer_eval([])

    # Verify runners.py source contains no canned numeric defaults in function signatures
    runners_src = Path(R.__file__).read_text(encoding="utf-8")
    tree = ast.parse(runners_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("run_"):
            for default in node.args.defaults + node.args.kw_defaults:
                if default is not None:
                    assert isinstance(default, ast.Constant) and default.value is None, (
                        f"{node.name} has non-None default {ast.dump(default)}"
                    )


def test_commit_gate_contract_against_persistent_atp():
    p = Plan("gate-contract")
    p.add_stmt(StmtNode("prem", Stmt(shape=Shape("A", ()))))
    p.add_stmt(StmtNode(
        "concl",
        Stmt(shape=Shape("B", (Const("arg"),), regime="finite", sort="Prop")),
        provenance=Provenance(
            source_span="conclusion source", extraction_confidence=0.8,
            producing_attempt="attempt-7",
        ),
    ))
    p.add_stmt(StmtNode("obl", Stmt(shape=Shape("C", ()))))
    p.add_inst(MethodInstance("m1", "S", ["prem"], "concl", obligations=["obl"]))

    lease_id = "p1/tpps-test-lease"
    prop = plan_to_gate_proposal(
        p, proof_id="p1", target_id="concl", base_revision=0,
        lease_id=lease_id, fencing_token=1)
    raw = prop.to_dict()
    assert raw["base_revision"] == 0
    assert raw["worker_class"] == "coordinator"
    assert all(
        op["id"].startswith("p1/") if op["op"] == "upsert_node"
        else (op["src"].startswith("p1/") and op["dst"].startswith("p1/") and op["edge_id"].startswith("p1/"))
        for op in raw["ops"]
    )
    edge_rels = {op["rel"] for op in raw["ops"] if op["op"] == "add_edge"}
    assert edge_rels == {"DEPENDS_ON", "HAS_TARGET"}
    assert next(op["dst"] for op in raw["ops"]
                if op["op"] == "add_edge" and op["rel"] == "HAS_TARGET") == "p1/concl"
    claim = next(op for op in raw["ops"]
                 if op.get("id") == "p1/concl" and op["op"] == "upsert_node")
    assert claim["fields"]["statement"] == repr(p.stmts["concl"].stmt)
    assert claim["fields"]["source_span"] == "conclusion source"
    assert claim["fields"]["extraction_confidence"] == 0.8
    assert claim["fields"]["producing_attempt"] == "attempt-7"
    assert not any(
        op.get("label") in {"FormalState", "TacticApplication"}
        or op.get("fields", {}).get("executor_result") == "lean-accepted"
        for op in raw["ops"]
    )

    persistent_src = Path(__file__).resolve().parents[2] / "persistent-atp" / "src"
    if not persistent_src.is_dir():
        pytest.skip("persistent-atp sibling repository not present")

    sys.path.insert(0, str(persistent_src))
    try:
        from commit_gate.gate import CommitGate
        from commit_gate.proposal import Proposal
        from commit_gate.state import MemoryView
        from commit_gate.store import JournalStore
        from commit_gate.validate import validate_proposal

        store = JournalStore()
        lease_args = inspect.signature(store.acquire_lease).parameters
        if "actor" in lease_args:
            fencing_token = store.acquire_lease(
                "p1", lease_id, actor=raw["actor"],
                worker_class=raw["worker_class"],
            )
        else:
            fencing_token = store.acquire_lease("p1", lease_id)
        leased_prop = plan_to_gate_proposal(
            p, proof_id="p1", target_id="concl", base_revision=0,
            actor=raw["actor"], worker_class=raw["worker_class"],
            lease_id=lease_id, fencing_token=fencing_token,
        )
        gate_prop = Proposal.from_dict(leased_prop.to_dict())
        view = MemoryView()
        assert validate_proposal(gate_prop, view) == []
        gate = CommitGate(view, store)
        res = submit_to_commit_gate(leased_prop, gate)
        assert res.accepted, f"CommitGate rejected: {res.rejections}"
        assert res.revision == 1
    finally:
        if str(persistent_src) in sys.path:
            sys.path.remove(str(persistent_src))

