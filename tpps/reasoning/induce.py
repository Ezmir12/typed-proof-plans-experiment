"""EBG completion → schema, open-slot strategy, informative failure."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from tpps.core.plan import Plan
from tpps.core.schema import CondTag, Condition, MethodSchema, SchemaRegistry, TrustRecord
from tpps.core.stmt import Shape, Term, unify_exact
from tpps.reasoning.creative import PlanLGG


@dataclass
class InducedSchema:
    schema: MethodSchema
    provenance: str  # "Compress(A, B); LGG + completion via <lemma>; θ_A, θ_B"


def complete_lgg(lgg: Shape, bindings: dict, via_lemma: str,
                 theta_a: dict, theta_b: dict, plan_a: str, plan_b: str,
                 conditions: list[Condition] | None = None,
                 obligation_templates: list[Shape] | None = None,
                 checker=None, elaborator: str = "", soundness: str = "") -> InducedSchema:
    """Background-theory completion resolves anti-unifier free vars.

    `bindings` maps each free `?U`/`?I` variable to its completed term.
    """
    resolved = lgg.instantiate(bindings)
    schema = MethodSchema(
        id=f"Induced-{via_lemma}",
        premises=[resolved],
        conclusion=resolved,
        conditions=list(conditions or []),
        obligation_templates=list(obligation_templates or []),
        trust=TrustRecord(),
        checker=checker or (lambda ctx: True),
        elaborator=elaborator,
        soundness_theorem=soundness,
    )
    prov = (f"Compress({plan_a}, {plan_b}); LGG + completion via {via_lemma}; "
            f"θ_A={theta_a} θ_B={theta_b}")
    return InducedSchema(schema, prov)


@dataclass
class Strategy:
    """Open method-slot strategy used when completion is unavailable."""
    id: str
    lgg: Shape
    open_slot: str
    known_fillers: list[str] = field(default_factory=list)

    def add_filler(self, filler: str) -> None:
        if filler not in self.known_fillers:
            self.known_fillers.append(filler)


@dataclass(frozen=True)
class InformativeFailure:
    plan_id: str
    schema_id: str
    failed_condition: str

    def critic_input(self) -> str:
        return (f"plan {self.plan_id} failed {self.schema_id} "
                f"at structural condition {self.failed_condition!r}")


def corrected_schema_name(base: str) -> str:
    return f"OneWay-{base}"


@dataclass(frozen=True)
class LibraryLemma:
    """Typed background-theory lemma used to complete an aligned PlanLGG."""

    id: str
    schema_ref: str
    required_conditions: tuple[str, ...]
    conclusion_template: Shape
    elaborator: str = ""
    soundness_theorem: str = ""


def _resolve_plan_lgg_subst(
    lgg: Shape,
    template: Shape,
    theta_left: dict[str, Term],
    theta_right: dict[str, Term],
) -> dict[str, Term] | None:
    """Derive completion substitutions purely from LGG, template, and θ_left/θ_right."""
    if not theta_left and not theta_right:
        return {}
    if (
        lgg.head != template.head
        or lgg.sort != template.sort
        or lgg.regime != template.regime
        or len(lgg.args) != len(template.args)
    ):
        return None
    subst = unify_exact(lgg.term(), template.term())
    if subst is None:
        return None
    # Keep only bindings for the anti-unification hole variables (?U...)
    return {k: v for k, v in subst.items() if k in theta_left or k in theta_right}


def complete_via_library_lemma(
    plan_lgg: PlanLGG,
    plan_left: Plan,
    plan_right: Plan,
    lemma: LibraryLemma,
    *,
    registry: SchemaRegistry | None = None,
) -> InducedSchema | Strategy | InformativeFailure:
    """Complete an aligned PlanLGG using a library lemma and plan metadata rules.

    Derives substitutions purely from ``plan_lgg.theta_left`` / ``theta_right``
    and validates both plans' ``mm2_rules`` against ``lemma.required_conditions``.
    """
    from tpps.domains.rewriting import (
        diagnose_mm2_structural,
        schema_library as rewriting_schema_library,
    )

    reg = registry or rewriting_schema_library()
    schema_obj = reg.schemas.get(lemma.schema_ref)

    for plan in (plan_left, plan_right):
        rules = plan.metadata.get("mm2_rules")
        if not isinstance(rules, (list, tuple)) or not rules:
            return InformativeFailure(plan.id, lemma.schema_ref, "finite")
        failed = diagnose_mm2_structural(rules, lemma.required_conditions)
        if failed:
            return InformativeFailure(plan.id, lemma.schema_ref, failed[0])
        if schema_obj is not None:
            ctx = {
                "rules": rules,
                "active_domain": plan.metadata.get("active_domain"),
                "initial_state": plan.metadata.get("initial_state"),
                "conditions": list(schema_obj.conditions),
            }
            for cond in schema_obj.conditions:
                if cond.tag is CondTag.S:
                    checker = schema_obj.condition_checkers.get(cond.predicate_ref)
                    if checker is None or not checker(ctx):
                        return InformativeFailure(
                            plan.id, lemma.schema_ref, cond.predicate_ref,
                        )

    left_tid = plan_lgg.alignment.pairs[-1][0]
    right_tid = plan_lgg.alignment.pairs[-1][1]
    left_shape = plan_left.stmts[left_tid].stmt.shape
    right_shape = plan_right.stmts[right_tid].stmt.shape
    if not plan_lgg.verify_reconstruction(left_shape, right_shape):
        return InformativeFailure(
            plan_left.id, lemma.schema_ref, "shape-reconstruction",
        )

    left_schemas = {inst.schema_ref for inst in plan_left.insts.values()}
    right_schemas = {inst.schema_ref for inst in plan_right.insts.values()}
    if left_schemas and right_schemas and left_schemas != right_schemas:
        strategy = Strategy(
            id=f"Strategy-{lemma.id}",
            lgg=plan_lgg.lgg,
            open_slot="?Method",
            known_fillers=sorted(left_schemas | right_schemas),
        )
        return strategy

    subst = _resolve_plan_lgg_subst(
        plan_lgg.lgg,
        lemma.conclusion_template,
        plan_lgg.theta_left,
        plan_lgg.theta_right,
    )
    if subst is None:
        return InformativeFailure(
            plan_left.id, lemma.schema_ref, "lemma-unification",
        )

    resolved = plan_lgg.lgg.instantiate(subst)
    if (
        resolved.head != lemma.conclusion_template.head
        or resolved.sort != lemma.conclusion_template.sort
        or resolved.regime != lemma.conclusion_template.regime
    ):
        return InformativeFailure(
            plan_left.id, lemma.schema_ref, "signature-mismatch",
        )

    conditions = [Condition(CondTag.S, c) for c in lemma.required_conditions]
    schema = MethodSchema(
        id=f"Induced-{lemma.id}",
        premises=[],
        conclusion=resolved,
        conditions=conditions,
        trust=TrustRecord(),
        checker=schema_obj.checker if schema_obj is not None else (lambda _ctx: True),
        condition_checkers=dict(schema_obj.condition_checkers) if schema_obj is not None else {},
        elaborator=lemma.elaborator or f"elab-{lemma.id}",
        soundness_theorem=lemma.soundness_theorem or lemma.id,
    )
    prov = (
        f"Compress({plan_left.id}, {plan_right.id}); LGG + completion via {lemma.id}; "
        f"theta_left={plan_lgg.theta_left} theta_right={plan_lgg.theta_right}"
    )
    return InducedSchema(schema=schema, provenance=prov)


def refine_deletion_failure(
    failure: InformativeFailure,
    failed_plan: Plan,
    *,
    registry: SchemaRegistry | None = None,
):
    """Build and typecheck a refined OneWayDeleteSaturation plan from an InformativeFailure."""
    from tpps.core.plan import Layer, MethodInstance, Provenance, StmtNode
    from tpps.core.stmt import Shape, Stmt
    from tpps.core.typecheck import check_plan
    from tpps.domains.rewriting import schema_library as rewriting_schema_library

    if failure.failed_condition != "no-remove":
        raise ValueError(f"cannot refine unsupported condition {failure.failed_condition!r}")

    reg = registry or rewriting_schema_library()
    refined = Plan(f"{failed_plan.id}-refined")
    for nid, node in failed_plan.stmts.items():
        refined.add_stmt(StmtNode(
            nid, node.stmt, layer=Layer.SPECULATIVE, provenance=node.provenance,
        ))
    refined.roles.extend(failed_plan.roles)
    refined.metadata.update(failed_plan.metadata)

    target_id = next(iter(refined.stmts))
    one_way_schema = reg.schemas["OneWayDeleteSaturation"]
    old_shape = refined.stmts[target_id].stmt.shape
    refined.stmts[target_id].stmt = Stmt(
        refined.stmts[target_id].stmt.context,
        Shape(
            old_shape.head,
            old_shape.args,
            regime=one_way_schema.conclusion.regime,
            sort=one_way_schema.conclusion.sort or old_shape.sort,
        ),
        one_way_schema.conclusion.regime,
    )
    refined.add_stmt(StmtNode(
        "obl-lex-decrease",
        Stmt(shape=Shape("LexDecrease", (refined.stmts[target_id].stmt.shape.args[0],), sort="RelSpace")),
        layer=Layer.SPECULATIVE,
        provenance=Provenance(producing_attempt=f"refine:{failure.schema_id}:{failure.failed_condition}"),
    ))
    refined.add_inst(MethodInstance(
        id="refined-one-way-delete",
        schema_ref="OneWayDeleteSaturation",
        premises=[],
        conclusion=target_id,
        obligations=["obl-lex-decrease"],
        layer=Layer.SPECULATIVE,
        provenance=Provenance(producing_attempt=failure.critic_input()),
    ))
    report = check_plan(refined, reg)
    return refined, report
