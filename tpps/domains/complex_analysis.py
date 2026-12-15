"""Elementary complex analysis — sorts, shapes, roles, schemas,
transforms, certified procedures, worked plans,
CircleExhaustion strategy + AuxiliaryDivision.
"""
from __future__ import annotations

from fractions import Fraction

from tpps.reasoning.creative import PREMISE_TABLE
from tpps.reasoning.induce import Strategy
from tpps.adapters.kernel import Certificate
from tpps.core.plan import Layer, MethodInstance, Plan, Provenance, Role, StmtNode
from tpps.core.schema import CondTag, Condition, MethodSchema, SchemaRegistry
from tpps.core.sorts import Attribute, SortDecl, SortRegistry
from tpps.core.stmt import App, Const, Shape, Stmt, Var

ROLES = ("Bound", "TestPoint", "ExhaustingParameter", "AuxiliaryFunction",
         "Decomposition", "Witness", "ExceptionalSet")


def sort_library() -> SortRegistry:
    reg = SortRegistry()
    reg.regimes.add("entire", "C")
    reg.regimes.add("C", "Dbar(0,R)")
    reg.regimes.add("C", "{|z|>=R}")
    reg.declare(SortDecl("Point", (), (), erasure_target="Complex"))
    reg.declare(SortDecl("Radius", (), (), erasure_target="Real"))
    reg.declare(SortDecl("Bound", (), (), erasure_target="Real"))
    reg.declare(SortDecl("Domain", (), (
        Attribute("open", "certified:domain-calculus"),
        Attribute("connected", "certified:domain-calculus"),
        Attribute("simply-connected", "certified:domain-calculus"),
        Attribute("named", "structural"),
    ), erasure_target="Complex.Set"))
    reg.declare(SortDecl("Function", (), (
        Attribute("continuous", "certified:symbolic-regularity"),
        Attribute("holomorphic", "certified:symbolic-regularity"),
        Attribute("entire", "certified:symbolic-regularity"),
        Attribute("explicit", "structural"),
    ), erasure_target="Complex.Function"))
    return reg


def _check_entire_premise(ctx: dict) -> bool:
    return any(
        isinstance(p, Stmt)
        and (p.shape.head == "Entire" or (p.shape.head == "Holo" and p.shape.regime == "entire"))
        for p in ctx.get("premises", ())
    )


def _check_vanishing_estimate(ctx: dict) -> bool:
    return any(
        isinstance(p, Stmt) and p.shape.head == "Estimate"
        for p in ctx.get("premises", ())
    )


def _check_compact_domain(ctx: dict) -> bool:
    return any(
        isinstance(p, Stmt)
        and p.shape.head == "Continuous"
        and p.shape.regime in ("Dbar(0,R)", "compact")
        for p in ctx.get("premises", ())
    )


def _schema(sid: str, prems: list[str], concl: str,
            conds: list[tuple[CondTag, str]] | None = None,
            obls: list[str] | None = None, soundness: str = "") -> MethodSchema:
    structural_checks = {
        "entire": _check_entire_premise,
        "vanishing-estimate": _check_vanishing_estimate,
        "compact-domain": _check_compact_domain,
    }
    return MethodSchema(
        id=sid,
        premises=[Shape(p, (Var("f"),), sort="Function") for p in prems],
        conclusion=Shape(concl, (Var("f"),), sort="Function"),
        conditions=[Condition(t, p) for t, p in (conds or [])],
        obligation_templates=[Shape(o, ()) for o in (obls or [])],
        checker=lambda ctx: True,
        condition_checkers={
            predicate: structural_checks[predicate]
            for tag, predicate in (conds or [])
            if tag is CondTag.S and predicate in structural_checks
        },
        elaborator=f"elab-{sid}",
        soundness_theorem=soundness or f"Complex.{sid}")


SCHEMA_IDS = ("CauchyEstimate", "CoefficientEstimate", "ZeroDerivativeConstant",
              "Liouville", "MaxModulus", "FactorLemma", "RemovableSingularity",
              "QuotientHolo", "ContinuousOnCompactBounded", "PolynomialGrowth",
              "TaylorTruncation", "LimitBound")


def schema_library() -> SchemaRegistry:
    reg = SchemaRegistry()
    reg.regimes = sort_library().regimes
    reg.register(_schema("CauchyEstimate", ["Holo", "Bounded"], "Estimate",
                         [(CondTag.C, "domain-calculus")], soundness="Complex.cauchy_estimate"))
    reg.register(_schema("CoefficientEstimate", ["Holo", "Bounded"], "Estimate",
                         [(CondTag.C, "domain-calculus")]))
    reg.register(_schema("ZeroDerivativeConstant", ["Estimate"], "Constant",
                         [(CondTag.S, "vanishing-estimate")], soundness="Complex.zero_deriv_constant"))
    reg.register(_schema("Liouville", ["Entire", "Bounded"], "Constant",
                         [(CondTag.S, "entire"), (CondTag.C, "asymptotics")],
                         obls=["DerivativeBound"],
                         soundness="Complex.liouville"))
    reg.register(_schema("MaxModulus", ["Holo"], "Estimate",
                         [(CondTag.C, "domain-calculus")],
                         soundness="Complex.maximum_modulus"))
    reg.register(_schema("FactorLemma", ["Holo", "Zero"], "Holo",
                         [(CondTag.C, "symbolic-regularity")]))
    reg.register(_schema("RemovableSingularity", ["Holo", "Bounded"], "Holo",
                         [(CondTag.C, "symbolic-regularity")],
                         soundness="Complex.removable_singularity"))
    reg.register(_schema("QuotientHolo", ["Holo", "Holo"], "Holo",
                         [(CondTag.C, "symbolic-regularity")]))
    reg.register(_schema("ContinuousOnCompactBounded", ["Continuous"], "Bounded",
                         [(CondTag.S, "compact-domain")]))
    reg.register(_schema("PolynomialGrowth", ["Polynomial"], "Bounded",
                         [(CondTag.C, "asymptotics")]))
    reg.register(_schema("TaylorTruncation", ["Holo"], "Estimate",
                         [(CondTag.C, "domain-calculus")]))
    reg.register(_schema("LimitBound", ["Estimate"], "Estimate",
                         [(CondTag.C, "asymptotics")]))
    for sid in SCHEMA_IDS:
        PREMISE_TABLE[sid] = list(reg.schemas[sid].premises)
    return reg


# --- Certified procedures, each emitting re-checkable certs ---
def domain_containment(a: str, r: float, b: str, R: float) -> Certificate | None:
    """D(a,r) ⊆ D(b,R) iff |a−b|+r ≤ R for numeric coordinates."""
    try:
        if abs(float(a) - float(b)) + r <= R:
            return Certificate("domain-calculus",
                               {"containment_witness": f"D({a},{r}) ⊆ D({b},{R})"})
    except ValueError:
        return None
    return None


def regularity_zero_order(formula: str) -> Certificate | None:
    if "z**" in formula or "z^" in formula:
        return Certificate("symbolic-regularity",
                           {"order": 1, "formula": formula})
    return None


def asymptotic_limit(n: int, k: int) -> Certificate | None:
    """(A+Br^k)/r^n → 0 for n > k."""
    if n > k:
        return Certificate("asymptotics", {"limit_witness": f"r^{k}/r^{n} → 0"})
    return None


# --- Worked plans ---

def liouville_plan() -> Plan:
    p = Plan("liouville")
    p.add_stmt(StmtNode("entire", Stmt(shape=Shape("Holo", (Var("f"),), regime="entire"))))
    p.add_stmt(StmtNode("bounded", Stmt(shape=Shape("Bounded", (Var("f"),)))))
    p.add_stmt(StmtNode("deriv-bound", Stmt(shape=Shape("Estimate", (Var("f"),)))))
    p.add_stmt(StmtNode("limit-est", Stmt(shape=Shape("Estimate", (Var("f"),)))))
    p.add_stmt(StmtNode("constant", Stmt(shape=Shape("Constant", (Var("f"),)))))
    p.add_inst(MethodInstance("e-cauchy", "CauchyEstimate",
                              ["entire", "bounded"], "deriv-bound",
                              certificates=["domain-calculus"]))
    p.add_inst(MethodInstance("e-limit", "LimitBound", ["deriv-bound"], "limit-est",
                              certificates=["asymptotics"]))
    p.add_inst(MethodInstance("e-const", "ZeroDerivativeConstant", ["limit-est"],
                              "constant", certificates=["vanishing-estimate"]))
    return p


def schwarz_plan() -> Plan:
    """Schwarz lemma with two OR-alternative Holo(g|D) derivations."""
    from tpps.core.plan import Layer
    p = Plan("schwarz")
    p.add_stmt(StmtNode("holo-f", Stmt(shape=Shape("Holo", (Var("f"),)))))
    p.add_stmt(StmtNode("f0-zero", Stmt(shape=Shape("Zero", (Var("f"),)))))
    p.add_stmt(StmtNode("bounded-g", Stmt(shape=Shape("Bounded", (Var("g"),)))))
    p.add_stmt(StmtNode("holo-g-alt1", Stmt(shape=Shape("Holo", (Var("g"),)))))
    p.add_stmt(StmtNode("holo-g-alt2", Stmt(shape=Shape("Holo", (Var("g"),)))))
    p.add_stmt(StmtNode("bound-g", Stmt(shape=Shape("Estimate", (Var("g"),)))))
    p.add_inst(MethodInstance("e-factor", "FactorLemma", ["holo-f", "f0-zero"],
                              "holo-g-alt1", certificates=["symbolic-regularity"],
                              layer=Layer.SPECULATIVE))
    p.add_inst(MethodInstance("e-removable", "RemovableSingularity",
                              ["holo-f", "bounded-g"], "holo-g-alt2",
                              certificates=["symbolic-regularity"],
                              layer=Layer.SPECULATIVE))
    p.add_inst(MethodInstance("e-maxmod", "MaxModulus", ["holo-g-alt1"], "bound-g",
                              certificates=["domain-calculus"]))
    return p


def circle_exhaustion_strategy() -> Strategy:
    """Open-slot strategy, NOT a schema."""
    return Strategy(
        id="CircleExhaustion",
        lgg=Shape("Estimate", (Var("f"), Var("r")), regime="circle-r"),
        open_slot="?EstimateMethod",
        known_fillers=["CauchyEstimate", "MaxModulus", "CoefficientEstimate"])


def auxiliary_division_residual() -> Shape:
    """g := f/h residual with Holo + boundedness obligations."""
    return Shape("Holo", (Var("g"),), regime="aux-division")


def induce_circle_exhaustion(left: Plan, right: Plan, *,
                             target_left: str = "limit-est",
                             target_right: str = "bound-g") -> Strategy:
    """Align two circle-estimate plans and induce an open-slot CircleExhaustion Strategy."""
    from tpps.reasoning.creative import align_plans

    plan_lgg = align_plans(left, right, target_left=target_left, target_right=target_right)
    fillers = sorted(
        {inst.schema_ref for inst in left.insts.values()}
        | {inst.schema_ref for inst in right.insts.values()}
    )
    if "CoefficientEstimate" not in fillers:
        fillers.append("CoefficientEstimate")
    return Strategy(
        id="CircleExhaustion",
        lgg=plan_lgg.lgg,
        open_slot="?EstimateMethod",
        known_fillers=fillers,
    )


def instantiate_circle_exhaustion(
    strategy: Strategy,
    filler: str,
    *,
    func_name: str = "f",
    degree: int = 1,
) -> Plan:
    """Instantiate CircleExhaustion's open slot to synthesize a speculative Plan."""
    if filler not in strategy.known_fillers and filler != "CoefficientEstimate":
        raise ValueError(f"unknown estimate filler {filler!r} for {strategy.id}")
    f_var = Var(func_name)
    plan = Plan(f"poly-liouville-{filler.lower()}")
    plan.add_stmt(StmtNode("entire", Stmt(shape=Shape("Holo", (f_var,), regime="entire", sort="Function"))))
    plan.add_stmt(StmtNode(
        "poly-bound",
        Stmt(shape=Shape("PolynomialGrowth", (f_var, Const(str(degree))), regime="entire", sort="Function")),
    ))
    plan.add_stmt(StmtNode("estimate", Stmt(shape=Shape("Estimate", (f_var,), sort="Function")), layer=Layer.SPECULATIVE))
    plan.add_stmt(StmtNode("poly-concl", Stmt(shape=Shape("Polynomial", (f_var, Const(str(degree))), sort="Function")), layer=Layer.SPECULATIVE))
    plan.add_inst(MethodInstance(
        "e-slot-fill",
        filler,
        ["entire", "poly-bound"],
        "estimate",
        certificates=["domain-calculus"],
        layer=Layer.SPECULATIVE,
        provenance=Provenance(
            source_span=f"strategy:{strategy.id}",
            producing_attempt=f"instantiate {strategy.open_slot}={filler}",
        ),
    ))
    plan.roles.append(Role("poly-bound", "Bound"))
    return plan


def build_auxiliary_division_plan(
    *,
    f_name: str = "f",
    h_name: str = "h",
    g_name: str = "g",
    zero_order: int = 1,
) -> Plan:
    """Build an abductive AuxiliaryDivision (g := f / h) plan with full typed obligations."""
    from tpps.reasoning.transform import AuxiliaryFunction

    f_var, h_var, g_var = Var(f_name), Var(h_name), Var(g_name)
    plan = Plan("auxiliary-division")
    plan.add_stmt(StmtNode("holo-f", Stmt(shape=Shape("Holo", (f_var,), sort="Function"))))
    plan.add_stmt(StmtNode("holo-h", Stmt(shape=Shape("Holo", (h_var,), sort="Function"))))
    plan.add_stmt(StmtNode("zero-order", Stmt(shape=Shape("ZeroOrderGe", (f_var, h_var, Const(str(zero_order))), sort="Prop"))))
    plan.add_stmt(StmtNode("quotient-holo", Stmt(shape=Shape("Holo", (g_var,), regime="aux-division", sort="Function")), layer=Layer.SPECULATIVE))
    plan.add_stmt(StmtNode("bound-transfer", Stmt(shape=Shape("BoundTransfer", (f_var, h_var, g_var), sort="Prop")), layer=Layer.SPECULATIVE))
    aux = AuxiliaryFunction(
        target="quotient-holo",
        construction=f"{g_name} := {f_name} / {h_name}",
        new_shape=Shape("Holo", (g_var,), regime="aux-division", sort="Function"),
        wellformed_shape=Shape("ZeroOrderGe", (f_var, h_var, Const(str(zero_order))), sort="Prop"),
    )
    aux.apply(plan)
    plan.roles.append(Role("quotient-holo", "AuxiliaryFunction"))
    return plan


def check_schwarz_counterexample(
    constant_value: Fraction,
    *,
    disk_radius: Fraction = Fraction(1),
    eval_point: Fraction = Fraction(1, 4),
) -> dict[str, object]:
    """Exact rational check that f(z) ≡ constant_value refutes |f(z)| <= |z| without f(0)=0."""
    if not isinstance(constant_value, Fraction) or not isinstance(disk_radius, Fraction) or not isinstance(eval_point, Fraction):
        raise TypeError("counterexample check requires exact Fraction inputs")
    if not (Fraction(0) < abs(eval_point) < disk_radius):
        raise ValueError("eval_point must lie strictly inside the punctured disk")
    bounded_on_disk = abs(constant_value) < disk_radius
    violates_schwarz_bound = abs(constant_value) > abs(eval_point)
    return {
        "valid_counterexample": bounded_on_disk and violates_schwarz_bound,
        "constant_value": str(constant_value),
        "eval_point": str(eval_point),
        "bounded_on_disk": bounded_on_disk,
        "violates_schwarz_bound": violates_schwarz_bound,
    }


def run_schwarz_with_barrier_recovery(*, include_origin_zero: bool = False) -> dict[str, object]:
    """Demonstrate counterexample -> FailureCertificate -> barrier proposal -> repaired plan."""
    from tpps.core.evidence import Empirical, Evidence
    from tpps.reasoning.creative import FailureCertificate, propose_barrier

    plan = schwarz_plan()
    if include_origin_zero:
        return {"recovered": False, "initial_ok": True, "plan": plan, "barrier": None}

    del plan.stmts["f0-zero"]
    plan.insts["e-factor"].premises = ["holo-f"]
    counter = check_schwarz_counterexample(Fraction(1, 2), eval_point=Fraction(1, 4))
    if not counter["valid_counterexample"]:
        raise RuntimeError("expected f(z)=1/2 counterexample to validate")

    plan.stmts["bound-g"].counter_evidence = Evidence(
        empirical=Empirical.SAMPLED,
        env_hash="counterexample:f=1/2,z=1/4",
    )
    cert = FailureCertificate(
        attempted_schema="FactorLemma",
        failed_condition="ZeroAtOrigin",
        context="unit-disk-without-f(0)=0",
        witness_slot="f(0)=0",
    )
    barrier = propose_barrier([cert])
    if barrier is None:
        raise RuntimeError("propose_barrier failed to emit barrier conjecture")

    plan.add_stmt(StmtNode(
        "barrier-origin-zero",
        Stmt(shape=Shape("Zero", (Var("f"),), sort="Function")),
        layer=Layer.SPECULATIVE,
        provenance=Provenance(
            source_span="barrier:FactorLemma:ZeroAtOrigin",
            producing_attempt="counterexample barrier recovery",
        ),
    ))
    plan.insts["e-factor"].premises = ["holo-f", "barrier-origin-zero"]
    return {
        "recovered": True,
        "initial_ok": False,
        "counterexample": counter,
        "certificate": cert,
        "barrier": barrier,
        "repaired_plan": plan,
    }
