"""Term rewriting / matching over MeTTa/MORK expression spaces.

Sorts, shapes, roles, schema library, MM2 step executor,
and worked plans.
"""
from __future__ import annotations

from tpps.reasoning.creative import PREMISE_TABLE
from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
from tpps.core.schema import CondTag, Condition, MethodSchema, SchemaRegistry
from tpps.core.sorts import Attribute, SortDecl, SortRegistry
from tpps.core.stmt import (App, BVar, Binder, Const, Shape, Stmt, Var,
                            apply_subst)

ROLES = ("RankingFunction", "Certificate", "CriticalPair", "Witness",
         "Invariant", "Simulation", "Decomposition", "Abstraction")


def sort_library() -> SortRegistry:
    reg = SortRegistry()
    # Canonical regime mappings between formal active-domain regime and shorthand
    reg.regimes.add("S_0 a finite RelSpace", "finite-active")
    reg.regimes.add("finite-active", "S_0 a finite RelSpace")
    reg.declare(SortDecl("Sym", (), (), erasure_target="Lean.String"))
    reg.declare(SortDecl("Var", (), (), erasure_target="Lean.String"))
    reg.declare(SortDecl("Expr", ("Sigma", "V"), (
        Attribute("ground", "structural"), Attribute("linear", "structural"),
        Attribute("size-le-k", "structural"), Attribute("depth-le-d", "structural"),
    ), erasure_target="Lean.Expr"))
    reg.declare(SortDecl("Rule", ("Sigma", "V"), (
        Attribute("left-linear", "structural"),), erasure_target="Rewriting.Rule"))
    reg.declare(SortDecl("TRS", ("Sigma", "V"), (
        Attribute("finite", "structural"), Attribute("left-linear", "structural"),
        Attribute("no-overlap", "certified:critical-pairs"),
        Attribute("orthogonal", "certified:critical-pairs"),
    ), erasure_target="Rewriting.TRS"))
    # Set and multiset sorts stay distinct: never unified or silently coerced.
    reg.declare(SortDecl("RelSpace", ("Sigma",), (Attribute("n", "structural"),),
                         erasure_target="Finset"))
    reg.declare(SortDecl("ResultMultiset", ("Sigma",), (), erasure_target="Multiset"))
    reg.declare(SortDecl("MM2Rule", ("Sigma", "V"), (
        Attribute("headed-antecedents", "structural"),
        Attribute("extensional-antecedents", "structural"),
        Attribute("flat-consequents", "structural"),
        Attribute("ext-range-restricted", "structural"),
        Attribute("no-remove", "structural"),
    ), erasure_target="MM2.Rule"))
    reg.declare(SortDecl("Strategy", (), (), erasure_target="Rewriting.Strategy"))
    reg.declare(SortDecl("Ordering", ("A",), (Attribute("well_founded", "structural"),),
                         erasure_target="Order"))
    return reg


def _schema(sid: str, prems: list[str], concl: str,
            conds: list[tuple[CondTag, str]] | None = None,
            obls: list[str] | None = None, soundness: str = "") -> MethodSchema:
    structural_checks = {
        "critical-pairs-joinable": lambda ctx: _has_premise_head(ctx, "Joinable"),
        "terminating": lambda ctx: _has_premise_head(ctx, "Terminates"),
        "simulation": lambda ctx: _has_premise_head(ctx, "Simulation"),
    }
    return MethodSchema(
        id=sid,
        premises=[Shape(p, (Var("R"),), sort="TRS") for p in prems],
        conclusion=Shape(concl, (Var("R"),), sort="TRS"),
        conditions=[Condition(t, p) for t, p in (conds or [])],
        obligation_templates=[Shape(o, (), sort="TRS") for o in (obls or [])],
        checker=lambda ctx: True,
        condition_checkers={
            predicate: structural_checks[predicate]
            for tag, predicate in (conds or [])
            if tag is CondTag.S and predicate in structural_checks
        },
        elaborator=f"elab-{sid}",
        soundness_theorem=soundness or f"Sound-{sid}")


def _has_premise_head(ctx: dict, expected: str) -> bool:
    return any(
        isinstance(premise, Stmt) and premise.shape.head == expected
        for premise in ctx.get("premises", ())
    )


SCHEMA_IDS = ("WFMeasure", "LPO", "PolyInterp", "CriticalPairLemma", "Newman",
              "Orthogonal", "ParallelClosed", "ToyamaModularity",
              "StructuralInduction", "SimulationSoundness",
              "ConfluenceToStrategyEquiv", "OutputSensitiveBound",
              "FiniteActiveDomainSaturation", "OneWayDeleteSaturation")


def schema_library() -> SchemaRegistry:
    reg = SchemaRegistry()
    reg.regimes = sort_library().regimes
    reg.register(MethodSchema(
        id="WFMeasure",
        premises=[Shape("Decreases", (Var("m"), Var("R")), sort="TRS"),
                  Shape("WF", (Var("O"),), sort="Ordering")],
        conclusion=Shape("Terminates", (Var("R"),), sort="TRS"),
        conditions=[Condition(CondTag.S, "wf-order")],
        obligation_templates=[Shape("Bounded", (Var("R"), Var("U")), sort="TRS"),
                              Shape("NoRemove", (Var("R"),), sort="TRS"),
                              Shape("Productive", (Var("R"),), sort="TRS")],
        roles=("RankingFunction", "Invariant"),
        checker=lambda ctx: True, elaborator="elab-WFMeasure",
        condition_checkers={
            "wf-order": lambda ctx: any(
                isinstance(premise, Stmt)
                and premise.shape.head == "WF"
                and premise.shape.sort == "Ordering"
                for premise in ctx.get("premises", ())
            ),
        },
        soundness_theorem="WellFounded.lt_wf"))
    reg.register(_schema("LPO", ["Decreases"], "Terminates",
                         [(CondTag.C, "lpo-oriented")], soundness="CeTA.LPO"))
    reg.register(_schema("PolyInterp", ["Decreases"], "Terminates",
                         [(CondTag.C, "poly-decreasing")], soundness="CeTA.PolyInterp"))
    reg.register(_schema("CriticalPairLemma", ["Joinable"], "LocallyConfluent",
                         [(CondTag.S, "critical-pairs-joinable")]))
    reg.register(_schema("Newman", ["Terminates", "LocallyConfluent"], "Confluent",
                         [(CondTag.S, "terminating")]))
    reg.register(_schema("Orthogonal", ["Orthogonal"], "Confluent",
                         [(CondTag.C, "no-overlap")]))
    reg.register(_schema("ParallelClosed", ["ParallelClosed"], "Confluent"))
    reg.register(_schema("ToyamaModularity", ["Terminates", "Terminates"], "Terminates",
                         [(CondTag.S, "disjoint-signature")]))
    reg.register(_schema("StructuralInduction", ["Preserves"], "Preserves",
                         [(CondTag.S, "motive-miller-pattern")]))
    reg.register(_schema("SimulationSoundness", ["Simulation"], "Sound",
                         [(CondTag.S, "simulation")]))
    reg.register(_schema("ConfluenceToStrategyEquiv", ["Confluent"], "Equiv",
                         [(CondTag.S, "strategy-independent")], obls=["EquivMultiset"]))
    reg.register(_schema("OutputSensitiveBound", ["Bound"], "Bound",
                         [(CondTag.C, "asymptotics")]))
    # Finite active-domain saturation has no logical premises, only structural/certified
    # conditions; regime "finite-active" corresponds to "S_0 a finite RelSpace".
    reg.register(MethodSchema(
        id="FiniteActiveDomainSaturation",
        premises=[],
        conclusion=Shape("Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"),
        conditions=[
            Condition(CondTag.S, "finite"),
            Condition(CondTag.S, "headed-antecedents"),
            Condition(CondTag.S, "extensional-antecedents"),
            Condition(CondTag.S, "flat-consequents"),
            Condition(CondTag.S, "ext-range-restricted"),
            Condition(CondTag.S, "no-remove"),
        ],
        obligation_templates=[],
        checker=_fads_structural_checker,
        condition_checkers=_mm2_condition_checkers(require_initial_state=True),
        elaborator="elab-FiniteActiveDomainSaturation",
        soundness_theorem="Sound-FiniteActiveDomainSaturation",
    ))
    reg.register(MethodSchema(
        id="OneWayDeleteSaturation",
        premises=[],
        conclusion=Shape("Terminates", (Var("R"),), regime="one-way-delete", sort="RelSpace"),
        conditions=[
            Condition(CondTag.S, "finite"),
            Condition(CondTag.S, "headed-antecedents"),
            Condition(CondTag.S, "extensional-antecedents"),
            Condition(CondTag.S, "flat-consequents"),
            Condition(CondTag.S, "ext-range-restricted"),
            Condition(CondTag.S, "one-way-delete"),
            Condition(CondTag.S, "lexicographic-measure"),
        ],
        obligation_templates=[],
        checker=_one_way_delete_structural_checker,
        condition_checkers=_mm2_condition_checkers(require_initial_state=True),
        elaborator="elab-OneWayDeleteSaturation",
        soundness_theorem="Sound-OneWayDeleteSaturation",
    ))
    for sid in SCHEMA_IDS:
        PREMISE_TABLE[sid] = list(reg.schemas[sid].premises)
    return reg


# --- MM2 structural attribute analyzers ---

from dataclasses import dataclass
from typing import Any, Callable, Sequence


def _item_vars(item: Any) -> set[str]:
    if isinstance(item, Var):
        return {item.name}
    if isinstance(item, Shape):
        out: set[str] = set()
        for arg in item.args:
            out |= _item_vars(arg)
        return out
    if isinstance(item, App):
        out = set()
        for arg in item.args:
            out |= _item_vars(arg)
        return out
    if isinstance(item, Binder) and item.body is not None:
        return _item_vars(item.body)
    if isinstance(item, (tuple, list)):
        out = set()
        for elem in item:
            out |= _item_vars(elem)
        return out
    return set()


def _item_head(item: Any) -> str | None:
    if isinstance(item, (Shape, App)):
        return item.head or None
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], str):
        return item[0]
    return None


def _item_args(item: Any) -> tuple[Any, ...]:
    if isinstance(item, (Shape, App)):
        return item.args
    if isinstance(item, (tuple, list)) and len(item) > 1:
        return tuple(item[1:])
    return ()


def check_finite(rules: Sequence["MM2Rule"]) -> bool:
    return (
        isinstance(rules, (list, tuple))
        and all(
            isinstance(rule, MM2Rule)
            and all(
                isinstance(items, (list, tuple))
                for items in (
                    rule.antecedents_ext,
                    rule.antecedents_grounded,
                    rule.consequents,
                    rule.conditions,
                    rule.remove_template,
                )
            )
            and all(callable(guard) for guard in rule.antecedents_grounded)
            and all(isinstance(condition, str) for condition in rule.conditions)
            for rule in rules
        )
    )


def check_headed_antecedents(rules: Sequence["MM2Rule"]) -> bool:
    if not check_finite(rules):
        return False
    for rule in rules:
        for ant in rule.antecedents_ext:
            if isinstance(ant, Var) or _item_head(ant) is None:
                return False
    return True


def check_flat_consequents(rules: Sequence["MM2Rule"]) -> bool:
    if not check_finite(rules):
        return False
    for rule in rules:
        for con in rule.consequents:
            if _item_head(con) is None:
                return False
            for arg in _item_args(con):
                if isinstance(arg, (Var, Const)):
                    continue
                if _item_vars(arg):  # variables nested deeper than depth 1
                    return False
    return True


def check_ext_range_restricted(rules: Sequence["MM2Rule"]) -> bool:
    if not check_finite(rules):
        return False
    for rule in rules:
        ext_vars: set[str] = set()
        for ant in rule.antecedents_ext:
            ext_vars |= _item_vars(ant)
        target_vars: set[str] = set()
        for con in rule.consequents:
            target_vars |= _item_vars(con)
        for rem in rule.remove_template:
            target_vars |= _item_vars(rem)
        if not target_vars.issubset(ext_vars):
            return False
    return True


def check_extensional_antecedents(rules: Sequence["MM2Rule"]) -> bool:
    if not check_headed_antecedents(rules) or not check_ext_range_restricted(rules):
        return False
    for rule in rules:
        ext_vars = set().union(*(_item_vars(ant) for ant in rule.antecedents_ext))
        for guard in rule.antecedents_grounded:
            if not isinstance(guard, IntLessThanGuard):
                return False
            if not {guard.left, guard.right}.issubset(ext_vars):
                return False
    return True


def check_no_remove(rules: Sequence["MM2Rule"]) -> bool:
    if not check_finite(rules):
        return False
    return all(len(rule.remove_template) == 0 for rule in rules)


def check_one_way_delete(rules: Sequence["MM2Rule"]) -> tuple[bool, set[str]]:
    if not check_finite(rules):
        return False, set()
    removals = [rem for rule in rules for rem in rule.remove_template]
    additions = [con for rule in rules for con in rule.consequents]
    if not removals or any(_item_head(item) is None for item in removals + additions):
        return False, set()
    rem_heads = {_item_head(rem) for rem in removals}
    if not rem_heads:
        return False, set()
    add_heads = {_item_head(con) for con in additions}
    overlap = {h for h in rem_heads & add_heads if h is not None}
    return len(overlap) == 0, overlap


def check_one_way_delete_measure(
    rules: Sequence["MM2Rule"],
    active_domain: Any,
    initial_state: Any,
) -> bool:
    """Check the hypotheses that make the paper's lexicographic measure decrease.

    The first component counts present facts headed by a removable predicate;
    every removal must match an extensional antecedent, so a firing step removes
    a present fact. The second counts missing ground instances of consequents
    over the finite subexpression domain. Disjoint add/remove heads ensure
    additions never increase the first component and removals never increase
    the second.
    """
    if not (
        check_finite(rules)
        and check_extensional_antecedents(rules)
        and check_flat_consequents(rules)
        and check_ext_range_restricted(rules)
        and _finite_initial_data(active_domain, initial_state, rules)
    ):
        return False
    one_way, _ = check_one_way_delete(rules)
    if not one_way:
        return False
    return all(
        removal in rule.antecedents_ext
        for rule in rules
        for removal in rule.remove_template
    ) and any(rule.remove_template for rule in rules)


_STRUCTURAL_CHECKS: dict[str, Callable[[Sequence["MM2Rule"]], bool]] = {
    "finite": check_finite,
    "headed-antecedents": check_headed_antecedents,
    "extensional-antecedents": check_extensional_antecedents,
    "flat-consequents": check_flat_consequents,
    "ext-range-restricted": check_ext_range_restricted,
    "no-remove": check_no_remove,
    "one-way-delete": lambda rules: check_one_way_delete(rules)[0],
}


def diagnose_mm2_structural(rules: Sequence["MM2Rule"],
                            required: Sequence[str]) -> list[str]:
    """Return names of structural conditions in `required` violated by `rules`."""
    failed: list[str] = []
    if not check_finite(rules):
        return [cond for cond in required]
    for cond in required:
        fn = _STRUCTURAL_CHECKS.get(cond)
        if fn is None or not fn(rules):
            failed.append(cond)
    return failed


def _fads_structural_checker(ctx: dict) -> bool:
    rules = ctx.get("rules")
    active_domain = ctx.get("active_domain")
    initial_state = ctx.get("initial_state")
    if not _finite_initial_data(active_domain, initial_state, rules):
        return False
    req = ("finite", "headed-antecedents", "extensional-antecedents",
           "flat-consequents", "ext-range-restricted", "no-remove")
    return len(diagnose_mm2_structural(rules, req)) == 0


def _one_way_delete_structural_checker(ctx: dict) -> bool:
    return check_one_way_delete_measure(
        ctx.get("rules"),
        ctx.get("active_domain"),
        ctx.get("initial_state"),
    )


def _mm2_condition_checkers(*, require_initial_state: bool = False):
    def check_condition(name: str, ctx: dict) -> bool:
        rules = ctx.get("rules")
        if name == "finite":
            if not check_finite(rules):
                return False
            return (
                not require_initial_state
                or _finite_initial_data(
                    ctx.get("active_domain"), ctx.get("initial_state"), rules)
            )
        if name == "lexicographic-measure":
            return check_one_way_delete_measure(
                ctx.get("rules"),
                ctx.get("active_domain"),
                ctx.get("initial_state"),
            )
        if name == "one-way-delete":
            return check_one_way_delete_measure(
                rules, ctx.get("active_domain"), ctx.get("initial_state"))
        check = _STRUCTURAL_CHECKS.get(name)
        return check is not None and check(rules)

    return {
        condition: (lambda ctx, condition=condition: check_condition(condition, ctx))
        for condition in (
            "finite", "headed-antecedents", "extensional-antecedents",
            "flat-consequents", "ext-range-restricted", "no-remove",
            "one-way-delete", "lexicographic-measure",
        )
    }


def _finite_initial_data(
    active_domain: Any,
    initial_state: Any,
    rules: Any = None,
) -> bool:
    if not (
        isinstance(active_domain, (tuple, list, set, frozenset))
        and all(isinstance(item, Const) for item in active_domain)
        and isinstance(initial_state, (tuple, list, set, frozenset))
        and all(_is_ground_fact(fact) for fact in initial_state)
    ):
        return False
    domain = set(active_domain)
    if not all(
        _item_constants(fact).issubset(domain)
        for fact in initial_state
    ):
        return False
    if rules is None:
        return True
    rule_constants = set().union(*(
        _item_constants(item)
        for rule in rules
        for item in (
            tuple(rule.antecedents_ext)
            + tuple(rule.consequents)
            + tuple(rule.remove_template)
        )
    ))
    return rule_constants.issubset(domain)


def _is_ground_fact(fact: Any) -> bool:
    if not isinstance(fact, (Shape, App)):
        return False
    return not _item_vars(fact)


def _item_constants(item: Any) -> set[Const]:
    if isinstance(item, Const):
        return {item}
    if isinstance(item, Shape):
        return set().union(*(_item_constants(arg) for arg in item.args))
    if isinstance(item, App):
        return set().union(*(_item_constants(arg) for arg in item.args))
    if isinstance(item, Binder) and item.body is not None:
        return _item_constants(item.body)
    if isinstance(item, (tuple, list)):
        return set().union(*(_item_constants(part) for part in item))
    return set()


# --- MM2 operational semantics ---


def _apply_subst_item(item: Any, theta: dict) -> Any:
    if hasattr(item, "substitute"):
        return item.substitute(theta)
    if hasattr(item, "instantiate"):
        return item.instantiate(theta)
    if isinstance(item, (Var, App, BVar, Const, Binder)):
        return apply_subst(item, theta)
    return item


@dataclass(frozen=True)
class IntLessThanGuard:
    left: str
    right: str

    def __call__(self, substitution: dict) -> bool:
        left = substitution.get(self.left)
        right = substitution.get(self.right)
        if not isinstance(left, Const) or not isinstance(right, Const):
            return False
        try:
            return int(left.value) < int(right.value)
        except (TypeError, ValueError):
            return False


@dataclass(frozen=True)
class MM2Rule:
    """Formal MeTTa/MORK-2 (MM2) rewrite rule: A1..Aj => Delta+; Delta-."""

    id: str
    antecedents_ext: tuple[Any, ...]
    antecedents_grounded: tuple[Callable[[dict], bool], ...] = ()
    consequents: tuple[Any, ...] = ()
    conditions: tuple[str, ...] = ()
    remove_template: tuple[Any, ...] = ()  # Explicit Delta- (empty = add-only)


    @property
    def is_no_remove(self) -> bool:
        """Theorem 6 condition: Delta-minus is empty (no facts removed)."""
        return len(self.remove_template) == 0


def mm2_step(state: frozenset, rule: MM2Rule | dict, theta: dict) -> frozenset | None:
    """Apply step S -> (S \\ Delta- theta) U Delta+ theta, requiring extensional
    antecedents to match state, guards to hold, and net change (S' != S).
    Does not require Delta- theta to be a subset of S."""
    if not isinstance(state, frozenset):
        raise TypeError("state must be a frozenset")
    if not isinstance(theta, dict):
        raise TypeError("substitution must be a dictionary")
    if isinstance(rule, MM2Rule):
        ext_antecedents = rule.antecedents_ext
        grounded_guards = rule.antecedents_grounded
        consequents = rule.consequents
        remove_templates = rule.remove_template
    else:
        if not isinstance(rule, dict):
            raise TypeError("rule must be an MM2Rule or a rule mapping")
        ext_antecedents = rule.get("antecedents_ext", [])
        grounded_guards = rule.get("antecedents_grounded", [])
        consequents = rule.get("consequents", [])
        remove_templates = rule.get("remove_template", ())

    collections = (
        ("extensional antecedents", ext_antecedents),
        ("grounded guards", grounded_guards),
        ("consequents", consequents),
        ("removal templates", remove_templates),
    )
    for label, values in collections:
        if not isinstance(values, (list, tuple)):
            raise TypeError(f"{label} must be a list or tuple")
    if not all(callable(guard) for guard in grounded_guards):
        raise TypeError("every grounded antecedent guard must be callable")
    matched_ext = {_apply_subst_item(a, theta) for a in ext_antecedents}
    if not matched_ext.issubset(set(state)):
        return None

    if not all(g(theta) for g in grounded_guards):
        return None

    delta_minus = {_apply_subst_item(r, theta) for r in remove_templates}
    delta_plus = {_apply_subst_item(c, theta) for c in consequents}
    new_state = (set(state) - delta_minus) | delta_plus
    if frozenset(new_state) == state:
        return None  # idle: no net change
    return frozenset(new_state)


def plan_a_rules() -> list[MM2Rule]:
    """Add-only taint-propagation MM2 rules."""
    p, c, d = Var("p"), Var("c"), Var("d")
    return [
        MM2Rule(
            id="tau1",
            antecedents_ext=(
                Shape("ClaimStatus", (p, c, Const("refuted"))),
                Shape("DependsOn", (p, d, c)),
            ),
            consequents=(Shape("Tainted", (p, d)),),
            conditions=("finite", "headed-antecedents", "extensional-antecedents",
                        "flat-consequents", "ext-range-restricted", "no-remove"),
            remove_template=(),
        ),
        MM2Rule(
            id="tau2",
            antecedents_ext=(
                Shape("Tainted", (p, c)),
                Shape("DependsOn", (p, d, c)),
            ),
            consequents=(Shape("Tainted", (p, d)),),
            conditions=("finite", "headed-antecedents", "extensional-antecedents",
                        "flat-consequents", "ext-range-restricted", "no-remove"),
            remove_template=(),
        ),
    ]


def plan_c_rules() -> list[MM2Rule]:
    """Frontier-recomputation MM2 rules on lease expiry (deletes LeaseActive)."""
    p, m, l, f = Var("p"), Var("m"), Var("l"), Var("f")
    return [
        MM2Rule(
            id="phi1",
            antecedents_ext=(
                Shape("LeaseActive", (p, m, l)),
                Shape("LeaseExpiry", (p, l, Var("t"))),
                Shape("Now", (Var("t_now"),)),
            ),
            antecedents_grounded=(IntLessThanGuard("t", "t_now"),),
            consequents=(Shape("MoveStatus", (p, m, Const("reopened"))),),
            remove_template=(Shape("LeaseActive", (p, m, l)),),
        ),
        MM2Rule(
            id="phi2",
            antecedents_ext=(
                Shape("MoveStatus", (p, m, Const("reopened"))),
                Shape("MoveFence", (p, m, f)),
            ),
            consequents=(Shape("FrontierEligible", (p, m)),),
            remove_template=(),
        ),
    ]


def match_and_step(state: frozenset, rule: MM2Rule) -> list[tuple[dict, frozenset]]:
    """Match extensional antecedents of rule against finite state, check guards,
    and return all valid (theta, next_state) transitions."""
    from tpps.core.stmt import Shape, unify_exact

    ext = list(rule.antecedents_ext)
    if not ext:
        # Monotonic rule without extensional antecedents
        res = mm2_step(state, rule, {})
        return [({}, res)] if res is not None else []

    matches: list[dict] = []

    def _match_ext(idx: int, current_subst: dict) -> None:
        if idx >= len(ext):
            matches.append(current_subst)
            return
        pat = ext[idx]
        pat_term = pat.term() if isinstance(pat, Shape) else pat
        for elem in state:
            elem_term = elem.term() if isinstance(elem, Shape) else elem
            if isinstance(pat_term, (Var, App, BVar, Const, Binder)) and isinstance(elem_term, (Var, App, BVar, Const, Binder)):
                sub = unify_exact(pat_term, elem_term, current_subst)
                if sub is not None:
                    _match_ext(idx + 1, sub)
            elif pat_term == elem_term:
                _match_ext(idx + 1, current_subst)

    _match_ext(0, {})

    results: list[tuple[dict, frozenset]] = []
    for theta in matches:
        nxt = mm2_step(state, rule, theta)
        if nxt is not None and (theta, nxt) not in results:
            results.append((theta, nxt))
    return results


# --- Worked plans ---

def boolean_confluence_plan() -> Plan:
    """Checker-only Boolean confluence, closes cleanly."""
    p = Plan("bool-confluence")
    p.add_stmt(StmtNode("terminates", Stmt(shape=Shape("Terminates", (Var("R"),)))))
    p.add_stmt(StmtNode("local-conf", Stmt(shape=Shape("LocallyConfluent", (Var("R"),)))))
    p.add_stmt(StmtNode("confluent", Stmt(shape=Shape("Confluent", (Var("R"),)))))
    p.add_inst(MethodInstance("e-newman", "Newman",
                              ["terminates", "local-conf"], "confluent",
                              certificates=["terminating"]))
    return p


def list_confluence_plan() -> Plan:
    """Abductive residual + two OR-alternative certified terminations."""
    p = Plan("list-confluence")
    p.add_stmt(StmtNode("decr-lpo", Stmt(shape=Shape("Decreases", (Var("R"),)))))
    p.add_stmt(StmtNode("decr-poly", Stmt(shape=Shape("Decreases", (Var("R"),)))))
    p.add_stmt(StmtNode("terminates", Stmt(shape=Shape("Terminates", (Var("R"),)))),
               )
    p.add_stmt(StmtNode("local-conf", Stmt(shape=Shape("LocallyConfluent", (Var("R"),)))))
    p.add_stmt(StmtNode("confluent", Stmt(shape=Shape("Confluent", (Var("R"),)))))
    # OR-alternative 1: LPO termination (speculative layer: competing attempts)
    p.add_inst(MethodInstance("e-lpo", "LPO", ["decr-lpo"], "terminates",
                              certificates=["lpo-oriented"], layer=Layer.SPECULATIVE))
    # OR-alternative 2: polynomial interpretation
    p.add_inst(MethodInstance("e-poly", "PolyInterp", ["decr-poly"], "terminates",
                              certificates=["poly-decreasing"], layer=Layer.SPECULATIVE))
    return p


def strategy_independence_cast_plan() -> Plan:
    """Set/multiset drift recorded as an explicit Bypass cast."""
    from tpps.reasoning.transform import Bypass
    p = Plan("strategy-independence")
    p.add_stmt(StmtNode("equiv-set",
                        Stmt(shape=Shape("Equiv", (), regime="as Set", sort="RelSpace"))))
    t = Bypass(Shape("Equiv", (), regime="as Set", sort="RelSpace"),
               Shape("Equiv", (), regime="as Multiset", sort="ResultMultiset"),
               blame="worker-attempt-7")
    t.apply(p)
    return p


def toyama_refutation() -> tuple[Plan, str]:
    """TerminationModularity refuted via witness (stays open)."""
    p = Plan("toyama")
    p.add_stmt(StmtNode("term-a", Stmt(shape=Shape("Terminates", (Var("R1"),)))))
    p.add_stmt(StmtNode("term-b", Stmt(shape=Shape("Terminates", (Var("R2"),)))))
    p.add_stmt(StmtNode("witness", Stmt(shape=Shape("Witness", (), regime="counterexample"))))
    return p, "ToyamaModularity refuted: disjoint-signature union admits infinite derivation"
