"""Worked examples: saturation plans, finite-active-domain induction, and FTA.
"""
from __future__ import annotations

from tpps.reasoning.creative import anti_unify_shapes
from tpps.domains import rewriting as RW
from tpps.reasoning.induce import InformativeFailure, Strategy, complete_lgg, corrected_schema_name
from tpps.core.plan import MethodInstance, Plan, Provenance, StmtNode, TransformRecord
from tpps.core.schema import (
    CondTag, Condition, MethodSchema, SchemaRegistry, TrustStatus,
)
from tpps.core.trust import TrustDecision
from tpps.core.stmt import App, Const, Shape, Stmt, Var


def example_registry() -> SchemaRegistry:
    """Rewriting schemas for examples; fixture trust is not review or replay."""
    reg = RW.schema_library()
    reg.allow_fixture_schemas = True
    for sid in reg.schemas:
        reg.promote(sid, decision=TrustDecision(
            TrustStatus.FIXTURE, "explicit example fixture"))
    return reg


def _saturation_plan(pid: str, active: str) -> Plan:
    p = Plan(pid)
    r = Var("R")
    p.add_stmt(StmtNode("active", Stmt(shape=Shape("ActiveDomain", (Const(active),)))))
    p.add_stmt(StmtNode("terminates", Stmt(shape=Shape(
        "Terminates", (r,), regime="finite-active", sort="RelSpace"))))
    p.add_inst(MethodInstance("e-fads", "FiniteActiveDomainSaturation",
                              [], "terminates"))
    p.metadata["mm2_rules"] = RW.plan_a_rules()
    p.metadata["active_domain"] = (Const(active), Const("refuted"))
    p.metadata["initial_state"] = ()
    return p


def plan_a() -> Plan:
    return _saturation_plan("plan-a", "S0")


def plan_b() -> Plan:
    return _saturation_plan("plan-b", "S1")


def plan_a_b_lgg() -> tuple[Shape, dict, dict]:
    """Least-general generalization: genuinely-different heads stay free ?U / ?I variables."""
    a = Shape("Terminates", (App("active", (Const("S0"),)), Var("I-a")),
              regime="finite-active")
    b = Shape("Terminates", (App("active", (Const("S1"),)), Var("I-b")),
              regime="finite-active")
    return anti_unify_shapes(a, b)


def theorem6_completion():
    """Completion of the LGG into FiniteActiveDomainSaturation via background-theory lemma."""
    lgg, sa, sb = plan_a_b_lgg()
    return complete_lgg(
        lgg, bindings={}, via_lemma="Lemma-5-active-domain-invariance",
        theta_a=sa, theta_b=sb, plan_a="plan-a", plan_b="plan-b",
        conditions=[Condition(CondTag.S, "no-remove")],
        obligation_templates=[],
        elaborator="(by (lemma active-domain ?R S0) (member GI))",
        soundness="Theorem-6-finite-active-domain-saturation")


def plan_c_failure() -> InformativeFailure:
    """Deletion-carrying plan fails FiniteActiveDomainSaturation at no-remove."""
    return InformativeFailure("plan-c", "FiniteActiveDomainSaturation", "no-remove")


def one_way_delete_schema() -> MethodSchema:
    """Corrected schema with lexicographic measure (no spurious premises)."""
    return MethodSchema(
        id=corrected_schema_name("DeleteSaturation"),
        premises=[],
        conclusion=Shape("Terminates", (Var("R"),), regime="one-way-delete", sort="RelSpace"),
        conditions=[Condition(CondTag.S, "lexicographic-measure",
                              "lexicographic (|{lease-active}|, |GI \\ S|)"),
                    Condition(CondTag.S, "one-way-delete")],
        checker=RW._one_way_delete_structural_checker,
        condition_checkers=RW._mm2_condition_checkers(require_initial_state=True),
        elaborator="elab-OneWay",
        soundness_theorem="Theorem-6b-one-way-delete")


def fta_plan() -> Plan:
    """FTA via Contradiction + AuxiliaryFunction transforms + Liouville schema."""
    p = Plan("fta")
    p.add_stmt(StmtNode("poly", Stmt(shape=Shape("Polynomial", (Var("p"),)))))
    p.add_stmt(StmtNode("no-root", Stmt(shape=Shape("NoRoot", (Var("p"),)))))
    p.add_stmt(StmtNode("holo-g", Stmt(shape=Shape("Entire", (Var("g"),), sort="Function"))))
    p.add_stmt(StmtNode("bounded-g", Stmt(shape=Shape("Bounded", (Var("g"),), sort="Function"))))
    p.add_stmt(StmtNode("deriv-bound", Stmt(shape=Shape("DerivativeBound", (),))))
    p.add_stmt(StmtNode("const-g", Stmt(shape=Shape("Constant", (Var("g"),), sort="Function"))))
    p.add_stmt(StmtNode("contra", Stmt(shape=Shape("False", ()))))
    p.transforms.append(TransformRecord(
        "tr-contra", "Contradiction", "no-root", "holo-g",
        provenance=Provenance(producing_attempt="fta-contradiction"),
    ))
    p.transforms.append(TransformRecord(
        "tr-aux", "AuxiliaryFunction", "holo-g", "bounded-g",
        provenance=Provenance(producing_attempt="fta-reciprocal"),
    ))
    p.add_inst(MethodInstance("e-liouv", "Liouville", ["holo-g", "bounded-g"], "const-g",
                              obligations=["deriv-bound"], certificates=["asymptotics"]))
    return p


def complex_registry() -> SchemaRegistry:
    """Complex-analysis schemas for examples; fixture trust is not review or replay."""
    from .domains import complex_analysis as CA
    reg = CA.schema_library()
    reg.allow_fixture_schemas = True
    for sid in reg.schemas:
        reg.promote(sid, decision=TrustDecision(
            TrustStatus.FIXTURE, "explicit example fixture"))
    return reg


def circle_exhaustion_demo() -> Strategy:
    from .domains.complex_analysis import circle_exhaustion_strategy
    s = circle_exhaustion_strategy()
    s.add_filler("CoefficientEstimate")
    return s
