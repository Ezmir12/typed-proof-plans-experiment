"""Domain + eval + end-to-end tests."""
from tpps import eval_harness as EV
from tpps.core import typecheck as T
from tpps.domains import complex_analysis as CA
from tpps.domains import rewriting as RW
from tpps.domains.rewriting import mm2_step
from tpps.core.schema import TrustStatus
from tpps.core.trust import TrustDecision


def test_rewriting_sorts_shapes_roles():
    reg = RW.sort_library()
    assert reg.get("RelSpace").erasure_target != reg.get("ResultMultiset").erasure_target
    lib = RW.schema_library()
    assert set(RW.SCHEMA_IDS) <= set(lib.schemas)
    assert set(RW.ROLES) >= {"RankingFunction", "Witness"}


def test_mm2_step_semantics():
    # MM2 rules are add-only by default; pass remove_template for explicit Delta- deletion.
    class Atom(str):
        def substitute(self, theta):
            return self

    s = frozenset({Atom("a"), Atom("c")})
    assert mm2_step(s, {"antecedents_ext": [Atom("a")],
                        "antecedents_grounded": [],
                        "consequents": [Atom("b")],
                        "remove_template": [Atom("a")]}, {}) \
        == frozenset({Atom("c"), Atom("b")})
    # Add-only default preserves matched antecedents
    assert mm2_step(s, {"antecedents_ext": [Atom("a")],
                        "antecedents_grounded": [], "consequents": [Atom("b")]}, {}) \
        == frozenset({Atom("a"), Atom("b"), Atom("c")})
    # idle: no net change
    assert mm2_step(s, {"antecedents_ext": [Atom("a")],
                        "antecedents_grounded": [], "consequents": [Atom("a")]}, {}) is None
    # antecedent absent
    assert mm2_step(s, {"antecedents_ext": [Atom("zzz")],
                        "antecedents_grounded": [], "consequents": [Atom("b")]}, {}) is None


def _promote_all(lib):
    lib.allow_fixture_schemas = True
    for sid in lib.schemas:
        lib.promote(sid, decision=TrustDecision(
            TrustStatus.FIXTURE, "domain-test fixture"))
    return lib


def test_rewriting_worked_plans_check():
    from tpps.examples import example_registry
    reg = example_registry()
    assert T.check_plan(RW.boolean_confluence_plan(), reg).ok
    list_report = T.check_plan(RW.list_confluence_plan(), reg)
    assert not list_report.ok
    assert all(not report.side_conditions_certified
               for report in list_report.instances)
    cast = RW.strategy_independence_cast_plan()
    assert not any(i.schema_ref == "Bypass" for i in cast.insts.values())
    assert cast.transforms[-1].kind == "Bypass"
    assert "worker-attempt-7" in cast.transforms[-1].provenance.producing_attempt
    _, note = RW.toyama_refutation()
    assert "refuted" in note


def test_complex_library_procedures_and_plans():
    reg = CA.sort_library()
    assert reg.route_attribute("Domain", "open") == "domain-calculus"
    assert reg.route_attribute("Function", "holomorphic") == "symbolic-regularity"
    lib = _promote_all(CA.schema_library())
    assert set(CA.SCHEMA_IDS) <= set(lib.schemas)
    assert CA.domain_containment("0", 1.0, "0", 2.0) is not None
    assert CA.domain_containment("0", 5.0, "0", 2.0) is None
    assert CA.regularity_zero_order("z**2") is not None
    assert CA.asymptotic_limit(3, 1) is not None
    assert CA.asymptotic_limit(1, 3) is None
    assert not T.check_plan(CA.liouville_plan(), lib).ok
    assert not T.check_plan(CA.schwarz_plan(), lib).ok
    strat = CA.circle_exhaustion_strategy()
    assert strat.open_slot == "?EstimateMethod" and "MaxModulus" in strat.known_fillers
    assert CA.auxiliary_division_residual().head == "Holo"


def test_section7_end_to_end():
    from tpps.examples import (example_registry, one_way_delete_schema, plan_a,
                               plan_a_b_lgg, plan_b, plan_c_failure,
                               theorem6_completion)
    reg = example_registry()
    assert T.check_plan(plan_a(), reg).ok
    assert T.check_plan(plan_b(), reg).ok
    lgg, _, _ = plan_a_b_lgg()
    assert any(str(a).startswith("?U") or str(a).startswith("Var")
               for a in lgg.args) or lgg.head.startswith("?U")
    induced = theorem6_completion()
    reg.register(induced.schema)
    fail = plan_c_failure()
    assert fail.failed_condition == "no-remove"
    assert fail.schema_id == "FiniteActiveDomainSaturation"
    fixed = one_way_delete_schema()
    assert any("lexicographic" in c.detail for c in fixed.conditions)


def test_fta_plan_checks_and_renders():
    from tpps.examples import complex_registry, fta_plan
    from tpps.core.evidence import Evidence
    from tpps.adapters.render import Register, render
    reg = complex_registry()
    plan = fta_plan()
    report = T.check_plan(plan, reg)
    assert not report.ok
    assert not report.instances[0].side_conditions_certified
    text = render(plan, "const-g", Evidence(), Register.ANNOTATED)
    assert "contradiction" in text.lower()


def test_nine_eval_protocols_run():
    assert EV.eval_extraction_fidelity(
        [{"target": 1, "regime": 1, "method": 1, "roles": 0, "dependencies": 1}]).metrics
    assert EV.eval_rendering_fidelity(
        [{"shape_ok": True, "regime_ok": True, "obl_ok": False}]).metrics["agreement"] == 0
    assert EV.eval_drift_detection(
        [{"recorded_as_cast": True}, {"recorded_as_cast": False}]).metrics["cast_rate"] == 0.5
    abl = EV.eval_induction_ablation({"dep-graph": 0.2, "prose-embeddings": 0.3,
                                      "anti-unif-alone": 0.5, "anti-unif+completion": 0.8})
    assert abl.metrics["strict_win"]
    assert EV.eval_auxiliary_synthesis(
        [{"construction_proposed": True, "obligations_match": True}]).metrics["proposed"] == 1
    assert EV.eval_negative_transfer([{"blocked": True}]).metrics["blocked_rate"] == 1
    assert EV.eval_residual_quality([4.0, 5.0]).metrics["mean_rating"] == 4.5
    assert EV.eval_formal_closure({"rewriting": (3, 4)}).metrics["rewriting"] == 0.75
    assert EV.eval_work_reduction(100, 20).metrics["reduction"] == pytest.approx(0.8)


def test_fads_rejects_empty_rule_set():
    from tpps.core.plan import MethodInstance, Plan, StmtNode
    from tpps.core.stmt import Const, Shape, Stmt, Var
    from tpps.core.typecheck import check_plan
    from tpps.domains import rewriting as RW

    plan = Plan("empty-rules")
    plan.add_stmt(StmtNode("t", Stmt(shape=Shape("Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"))))
    plan.add_inst(MethodInstance("i", "FiniteActiveDomainSaturation", [], "t"))
    plan.metadata["mm2_rules"] = ()
    plan.metadata["active_domain"] = (Const("a"),)
    plan.metadata["initial_state"] = ()
    report = check_plan(plan, RW.schema_library())
    assert not report.ok


def test_complex_analysis_structural_checks_regime_cover_and_abduction():
    from fractions import Fraction
    from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
    from tpps.core.stmt import Shape, Stmt, Var
    from tpps.core.typecheck import check_plan
    from tpps.domains import complex_analysis as CA
    from tpps.reasoning.backward_chain import BackwardChainer

    reg = CA.schema_library()

    # CondTag.S: ContinuousOnCompactBounded accepts Dbar(0,R) and rejects entire
    p_compact = Plan("compact-ok")
    p_compact.add_stmt(StmtNode("cont", Stmt(shape=Shape("Continuous", (Var("f"),), regime="Dbar(0,R)", sort="Function"))))
    p_compact.add_stmt(StmtNode("bnd", Stmt(shape=Shape("Bounded", (Var("f"),), sort="Function"))))
    p_compact.add_inst(MethodInstance("i", "ContinuousOnCompactBounded", ["cont"], "bnd", layer=Layer.SPECULATIVE))
    assert check_plan(p_compact, reg).ok

    p_noncompact = Plan("compact-bad")
    p_noncompact.add_stmt(StmtNode("cont", Stmt(shape=Shape("Continuous", (Var("f"),), regime="entire", sort="Function"))))
    p_noncompact.add_stmt(StmtNode("bnd", Stmt(shape=Shape("Bounded", (Var("f"),), sort="Function"))))
    p_noncompact.add_inst(MethodInstance("i", "ContinuousOnCompactBounded", ["cont"], "bnd", layer=Layer.SPECULATIVE))
    assert not check_plan(p_noncompact, reg).ok

    # 2-element regime-union cover search: C -> Dbar(0,R) U {|z|>=R}
    chainer = BackwardChainer(reg, regime_covers={"C": ("Dbar(0,R)", "{|z|>=R}")})
    goal = chainer.search(
        Shape("Bounded", (Var("g"),), regime="C", sort="Function"),
        known_heads={"Continuous@Dbar(0,R)", "Polynomial@{|z|>=R}"},
    )
    assert goal.is_closed
    assert goal.alternatives[0].schema_id == "RegimeCover(C)"

    # CircleExhaustion induction + Polynomial-growth Liouville synthesis (stays SPECULATIVE)
    strat = CA.induce_circle_exhaustion(CA.liouville_plan(), CA.schwarz_plan())
    assert strat.id == "CircleExhaustion"
    assert strat.open_slot == "?EstimateMethod"
    poly_plan = CA.instantiate_circle_exhaustion(strat, "CoefficientEstimate", degree=2)
    assert poly_plan.stmts["estimate"].layer is Layer.SPECULATIVE
    assert not check_plan(poly_plan, reg).ok  # CondTag.C domain-calculus remains unverified without an exact checker

    # AuxiliaryDivision abduction carries typed obligations
    aux_plan = CA.build_auxiliary_division_plan()
    assert len(aux_plan.transforms) == 1
    assert any(node.stmt.shape.head == "ZeroOrderGe" for node in aux_plan.stmts.values())
    assert any(node.stmt.shape.head == "BoundTransfer" for node in aux_plan.stmts.values())

    # Checked counterexample f(z)=1/2 -> FailureCertificate -> barrier recovery
    assert CA.check_schwarz_counterexample(Fraction(1, 2), eval_point=Fraction(1, 4))["valid_counterexample"]
    recovery = CA.run_schwarz_with_barrier_recovery(include_origin_zero=False)
    assert recovery["recovered"] is True
    assert recovery["barrier"].witness_slot == "f(0)=0"
    assert "barrier-origin-zero" in recovery["repaired_plan"].stmts


import pytest  # noqa: E402
