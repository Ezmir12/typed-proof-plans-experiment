"""Tests for equational rewriting, recursive backward chaining, and version spaces."""
import pytest

from tpps.core.plan import Plan, StmtNode
from tpps.core.schema import CondTag, Condition, MethodSchema, SchemaRegistry, TrustRecord
from tpps.core.stmt import App, Const, Shape, Stmt, Var
from tpps.domains.rewriting import MM2Rule, match_and_step, mm2_step
from tpps.reasoning.backward_chain import (
    BackwardChainer,
    CRITIC_CLASSES,
    TypedResidual,
    backward_chain,
    classify_residual,
)
from tpps.reasoning.version_space import SortClashError, VersionSpace


# --- MM2 Rewriting Tests ---


def test_mm2_rule_step_consumes_delta_minus_and_adds_delta_plus():
    # remove_template specifies Delta- independently of matched antecedents_ext.
    rule = MM2Rule(
        id="rewrite-eval",
        antecedents_ext=(Shape("Redex", (Var("x"),)),),
        consequents=(Shape("Val", (Var("x"),)),),
        remove_template=(Shape("Redex", (Var("x"),)),),
    )

    state = frozenset({
        Shape("Redex", (Const("42"),)),
        Shape("Untouched", (Const("keep-me"),)),
    })

    theta = {"x": Const("42")}
    next_state = mm2_step(state, rule, theta)

    assert next_state is not None
    # Delta-minus consumed
    assert Shape("Redex", (Const("42"),)) not in next_state
    # Delta-plus added
    assert Shape("Val", (Const("42"),)) in next_state
    # Untouched state elements preserved
    assert Shape("Untouched", (Const("keep-me"),)) in next_state


def test_mm2_rule_rejects_when_antecedent_absent_or_idle():
    rule = MM2Rule(
        id="rewrite-step",
        antecedents_ext=(Shape("Need", (Const("missing"),)),),
        consequents=(Shape("Produced", ()),),
    )
    state = frozenset({Shape("Need", (Const("present"),))})
    # Missing antecedent
    assert mm2_step(state, rule, {}) is None

    # Idle step (no net change) returns None
    idle_rule = MM2Rule(
        id="idle-step",
        antecedents_ext=(Shape("Keep", ()),),
        consequents=(Shape("Keep", ()),),
    )
    assert mm2_step(frozenset({Shape("Keep", ())}), idle_rule, {}) is None


def test_mm2_grounded_guards_block_transition():
    rule = MM2Rule(
        id="guarded-rule",
        antecedents_ext=(Shape("Num", (Var("n"),)),),
        antecedents_grounded=(lambda theta: int(theta["n"].value) > 10,),
        consequents=(Shape("BigNum", (Var("n"),)),),
    )
    state = frozenset({Shape("Num", (Const("5"),))})
    assert mm2_step(state, rule, {"n": Const("5")}) is None

    state_ok = frozenset({Shape("Num", (Const("25"),))})
    res = mm2_step(state_ok, rule, {"n": Const("25")})
    assert res is not None
    assert Shape("BigNum", (Const("25"),)) in res


def test_match_and_step_finds_substitutions_automatically():
    rule = MM2Rule(
        id="auto-step",
        antecedents_ext=(Shape("Edge", (Var("a"), Var("b"))),),
        consequents=(Shape("Path", (Var("a"), Var("b"))),),
    )
    state = frozenset({
        Shape("Edge", (Const("node1"), Const("node2"))),
        Shape("Edge", (Const("node2"), Const("node3"))),
    })

    transitions = match_and_step(state, rule)
    assert len(transitions) == 2
    # Verify substitution produced for one match
    substs = [theta for theta, _ in transitions]
    assert any(s["a"] == Const("node1") and s["b"] == Const("node2") for s in substs)


# --- Backward Chaining Tests ---


def _chainer_registry() -> SchemaRegistry:
    reg = SchemaRegistry()
    # Schema 1: Goal <- Premise1 AND Premise2
    reg.register(MethodSchema(
        id="rule-and",
        premises=[Shape("Premise1", (Var("x"),)), Shape("Premise2", (Var("x"),))],
        conclusion=Shape("Goal", (Var("x"),)),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab-and",
        soundness_theorem="sound",
    ))
    # Schema 2: Premise1 <- BaseFact
    reg.register(MethodSchema(
        id="rule-base",
        premises=[Shape("BaseFact", (Var("x"),))],
        conclusion=Shape("Premise1", (Var("x"),)),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab-base",
        soundness_theorem="sound",
    ))
    # Schema 3: Goal <- AltFact (OR-alternative)
    reg.register(MethodSchema(
        id="rule-alt",
        premises=[Shape("AltFact", (Var("x"),))],
        conclusion=Shape("Goal", (Var("x"),)),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab-alt",
        soundness_theorem="sound",
    ))
    return reg


def test_recursive_backward_chain_and_or_derivation():
    reg = _chainer_registry()
    chainer = BackwardChainer(reg, max_depth=4)

    target = Shape("Goal", (Const("foo"),))
    # BaseFact and Premise2 are known axioms
    known = {"BaseFact", "Premise2"}

    goal_node = chainer.search(target, known_heads=known)
    assert goal_node.is_closed
    # No residuals when derivation closes cleanly
    assert goal_node.collect_residuals() == []


def test_recursive_backward_chain_residual_on_gap():
    reg = _chainer_registry()
    chainer = BackwardChainer(reg, max_depth=4)

    target = Shape("Goal", (Const("foo"),))
    # Only BaseFact is known; Premise2 and AltFact remain unproducible
    known = {"BaseFact"}

    goal_node = chainer.search(target, known_heads=known)
    assert not goal_node.is_closed
    residuals = goal_node.collect_residuals()
    assert len(residuals) >= 1
    # Gaps reported with their origin schemas
    res_origins = {r.origin_schema for r in residuals}
    assert "rule-and" in res_origins or "rule-alt" in res_origins


def test_backward_chain_budget_and_cycle_limits():
    reg = SchemaRegistry()
    # Cyclic rule: Loop(x) <- Loop(x)
    reg.register(MethodSchema(
        id="cycle-rule",
        premises=[Shape("Loop", (Var("x"),))],
        conclusion=Shape("Loop", (Var("x"),)),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab-cycle",
        soundness_theorem="sound",
    ))
    chainer = BackwardChainer(reg, max_depth=3, max_nodes=10)
    target = Shape("Loop", (Const("val"),))
    goal = chainer.search(target)

    assert not goal.is_closed
    residuals = goal.collect_residuals()
    assert any(r.origin_schema in ("cycle", "budget-exhausted") for r in residuals)


# --- Version Space Refinement Tests ---


def test_version_space_candidate_specific_refinement():
    vs = VersionSpace()
    s1 = MethodSchema(
        id="candidate-saturation",
        premises=[Shape("Saturated", (Var("R"),))],
        conclusion=Shape("Terminates", (Var("R"),)),
        conditions=[Condition(CondTag.S, "finite")],
        checker=lambda ctx: True,
        elaborator="elab-sat",
        soundness_theorem="sound",
    )
    s2 = MethodSchema(
        id="candidate-lpo",
        premises=[Shape("Decreases", (Var("R"),))],
        conclusion=Shape("Terminates", (Var("R"),)),
        conditions=[],
        checker=lambda ctx: True,
        elaborator="elab-lpo",
        soundness_theorem="sound",
    )
    vs.register_candidate(s1)
    vs.register_candidate(s2)

    # Refine only candidate-saturation on negative counter-evidence
    refined = vs.refine_on_negative(
        failed_schema_id="candidate-saturation",
        failed_condition="no-remove",
        new_condition_tag=CondTag.S,
        new_condition_predicate="no-remove",
        new_schema_id="OneWay-Saturation",
    )

    # Failing schema produced a refined candidate with the restricted condition
    assert refined.id == "OneWay-Saturation"
    assert any(c.predicate_ref == "no-remove" for c in refined.conditions)

    # Original s2 is untouched and unaffected
    assert "candidate-lpo" in vs.candidates
    assert vs.candidates["candidate-lpo"] == s2


def _saturation_plan_from_rules(plan_id: str, rule_tag: str, rules, active_domain, initial_state) -> Plan:
    from tpps.core.plan import Role

    p = Plan(plan_id)
    p.add_stmt(StmtNode(
        "target",
        Stmt(shape=Shape("Terminates", (Const(rule_tag),), regime="finite-active", sort="RelSpace")),
    ))
    p.roles.append(Role("target", "RankingFunction"))
    p.metadata["mm2_rules"] = rules
    p.metadata["active_domain"] = tuple(active_domain)
    p.metadata["initial_state"] = tuple(initial_state)
    return p


def test_role_seeded_alignment_merge_and_computed_induction():
    from tpps.core.schema import TrustStatus
    from tpps.core.stmt import Const
    from tpps.domains import rewriting as RW
    from tpps.reasoning.creative import Alignment, align_plans, merge_plans
    from tpps.reasoning.induce import (
        InducedSchema,
        InformativeFailure,
        LibraryLemma,
        complete_via_library_lemma,
        refine_deletion_failure,
    )
    from tpps.reasoning.transform import SortClashError

    taint_rules = RW.taint_saturation_rules()
    tc_rules = RW.transitive_closure_rules()
    held_out_rules = RW.two_hop_reachability_rules()

    taint_trace = RW.run_mm2_to_saturation(
        (Shape("ClaimStatus", (Const("p1"), Const("c1"), Const("refuted"))),
         Shape("DependsOn", (Const("p1"), Const("c2"), Const("c1")))),
        taint_rules,
    )
    tc_trace = RW.run_mm2_to_saturation(
        (Shape("Edge", (Const("n1"), Const("n2"))),
         Shape("Edge", (Const("n2"), Const("n3")))),
        tc_rules,
    )
    held_out_trace = RW.run_mm2_to_saturation(
        (Shape("Link", (Const("u1"), Const("u2"))),
         Shape("Link", (Const("u2"), Const("u3")))),
        held_out_rules,
    )
    assert len(taint_trace) >= 2 and len(tc_trace) >= 2 and len(held_out_trace) >= 2

    p_taint = _saturation_plan_from_rules(
        "taint-sat", "R_taint", taint_rules,
        (Const("p1"), Const("c1"), Const("c2"), Const("refuted")),
        taint_trace[0],
    )
    p_tc = _saturation_plan_from_rules(
        "tc-sat", "R_tc", tc_rules,
        (Const("n1"), Const("n2"), Const("n3")),
        tc_trace[0],
    )
    p_held = _saturation_plan_from_rules(
        "held-out-sat", "R_held", held_out_rules,
        (Const("u1"), Const("u2"), Const("u3")),
        held_out_trace[0],
    )

    lemma = LibraryLemma(
        id="FiniteActiveDomainSaturation",
        schema_ref="FiniteActiveDomainSaturation",
        required_conditions=("finite", "headed-antecedents", "extensional-antecedents",
                             "flat-consequents", "ext-range-restricted", "no-remove"),
        conclusion_template=Shape("Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"),
    )

    for left, right in ((p_taint, p_tc), (p_tc, p_held)):
        plan_lgg = align_plans(left, right)
        assert plan_lgg.alignment.role_anchors
        assert plan_lgg.verify_reconstruction(
            left.stmts["target"].stmt.shape,
            right.stmts["target"].stmt.shape,
        )
        merged = merge_plans(left, right, plan_lgg)
        assert any(o.head == "LawHolds" for o in merged.obligations)

        induced = complete_via_library_lemma(plan_lgg, left, right, lemma)
        assert isinstance(induced, InducedSchema)
        assert induced.schema.trust.status is TrustStatus.CANDIDATE

    # Deletion rules fail FADS at no-remove and refine to OneWayDeleteSaturation
    del_rules = RW.one_way_delete_rules()
    del_init = (Shape("LeaseActive", (Const("p1"), Const("l1"))),)
    del_dom = (Const("p1"), Const("l1"))
    p_del = _saturation_plan_from_rules("del-sat", "R_del", del_rules, del_dom, del_init)

    failure = complete_via_library_lemma(align_plans(p_taint, p_del), p_taint, p_del, lemma)
    assert isinstance(failure, InformativeFailure)
    assert failure.failed_condition == "no-remove"
    refined_plan, refined_report = refine_deletion_failure(failure, p_del)
    assert refined_report.ok, refined_report.diagnostic
    assert refined_plan.insts["refined-one-way-delete"].schema_ref == "OneWayDeleteSaturation"

    # Hard sort clash is rejected by merge_plans
    p_other_sort = Plan("other-sort")
    p_other_sort.add_stmt(StmtNode(
        "target",
        Stmt(shape=Shape("Terminates", (Const("R_other"),), regime="finite-active", sort="TRS")),
    ))
    with pytest.raises(SortClashError):
        merge_plans(p_taint, p_other_sort, Alignment(pairs=(("target", "target"),)))


def test_rewriting_deferred_structural_validators_reject_invalid_inputs():
    from tpps.core.plan import MethodInstance
    from tpps.core.stmt import App, Const
    from tpps.core.typecheck import check_plan
    from tpps.domains import rewriting as RW

    reg = RW.schema_library()

    # ToyamaModularity rejects identical/overlapping TRS signatures
    p_toyama = Plan("toyama-overlap")
    p_toyama.add_stmt(StmtNode("p0", Stmt(shape=Shape("Terminates", (Var("R1"),), sort="TRS"))))
    p_toyama.add_stmt(StmtNode("p1", Stmt(shape=Shape("Terminates", (Var("R1"),), sort="TRS"))))
    p_toyama.add_stmt(StmtNode("c", Stmt(shape=Shape("Terminates", (App("Union", (Var("R1"), Var("R1"))),), sort="TRS"))))
    p_toyama.add_inst(MethodInstance("i", "ToyamaModularity", ["p0", "p1"], "c"))
    assert not check_plan(p_toyama, reg).ok

    # StructuralInduction rejects non-Miller motive (non-Var argument)
    p_ind = Plan("ind-non-miller")
    p_ind.add_stmt(StmtNode("p0", Stmt(shape=Shape("Preserves", (Var("f"),), sort="TRS"))))
    p_ind.add_stmt(StmtNode("c", Stmt(shape=Shape("Preserves", (Const("c0"),), sort="TRS"))))
    p_ind.add_inst(MethodInstance("i", "StructuralInduction", ["p0"], "c"))
    assert not check_plan(p_ind, reg).ok

    # ConfluenceToStrategyEquiv rejects empty rules metadata
    p_conf = Plan("conf-empty-rules")
    p_conf.add_stmt(StmtNode("p0", Stmt(shape=Shape("Confluent", (Var("R"),), sort="TRS"))))
    p_conf.add_stmt(StmtNode("c", Stmt(shape=Shape("Equiv", (Var("R"),), sort="TRS"))))
    p_conf.add_stmt(StmtNode("o0", Stmt(shape=Shape("EquivMultiset", (), sort="TRS"))))
    p_conf.add_inst(MethodInstance("i", "ConfluenceToStrategyEquiv", ["p0"], "c", obligations=["o0"]))
    p_conf.metadata["mm2_rules"] = ()
    assert not check_plan(p_conf, reg).ok

