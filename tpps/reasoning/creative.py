"""Abduction, analogy (align + anti-unify + score), blending,
representation change, obstruction inversion.

The LLM may only fill typed holes / narrate; typed structure
on both sides of such a call is produced and checked deterministically here.
PLN strength/confidence stays on annotations and never enters aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from tpps.core.plan import Layer, MethodInstance, Plan, Provenance, Role, StmtNode
from tpps.core.stmt import App, BVar, Binder, Const, Shape, Stmt, Term, Var, apply_subst, unify_exact
from tpps.reasoning.transform import SortClashError


# PLN annotation quarantined from evidence aggregation.
@dataclass(frozen=True)
class PlnAnnotation:
    strength: float
    confidence: float
    note: str = ""


# --- Abduction ---

from .backward_chain import (
    CRITIC_CLASSES,
    TypedResidual,
    backward_chain,
    classify_residual,
)

# Premise table, extended by domain modules at import time.
PREMISE_TABLE: dict[str, list[Shape]] = {}


def _premises_of(schema_id: str) -> list[Shape]:
    return PREMISE_TABLE.get(schema_id, [])


# --- Analogy: align + anti-unify + score ---

@dataclass(frozen=True)
class AlignmentWeights:
    """Explicit heuristic weights for role-seeded plan alignment."""

    schema_weight: float = 2.0
    role_weight: float = 1.5
    shape_weight: float = 1.0


@dataclass(frozen=True)
class Alignment:
    pairs: tuple[tuple[str, str], ...]  # (node_a, node_b)
    score: float = 0.0
    role_anchors: tuple[tuple[str, str, str], ...] = ()  # (role, node_a, node_b)
    weights: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class PlanLGG:
    """Typed anti-unification result pairing aligned plans with full-shape witnesses."""

    alignment: Alignment
    lgg: Shape
    theta_left: dict[str, Term]
    theta_right: dict[str, Term]

    def verify_reconstruction(self, left_shape: Shape, right_shape: Shape) -> bool:
        return (
            self.lgg.instantiate(self.theta_left) == left_shape
            and self.lgg.instantiate(self.theta_right) == right_shape
        )


def _primary_target_node(plan: Plan, explicit_id: str | None = None) -> str:
    if explicit_id is not None:
        if explicit_id not in plan.stmts:
            raise KeyError(f"target statement {explicit_id!r} not in plan {plan.id!r}")
        return explicit_id
    if not plan.stmts:
        raise ValueError(f"plan {plan.id!r} has no statements to align")
    conclusions = {inst.conclusion for inst in plan.insts.values()}
    premises = {p for inst in plan.insts.values() for p in inst.premises}
    sinks = [nid for nid in conclusions - premises if nid in plan.stmts]
    if sinks:
        return sorted(sinks)[0]
    return list(plan.stmts.keys())[-1]


def align_plans(
    plan_left: Plan,
    plan_right: Plan,
    *,
    weights: AlignmentWeights | None = None,
    target_left: str | None = None,
    target_right: str | None = None,
) -> PlanLGG:
    """Align two plans by shared schemas and Plan.roles, then anti-unify their targets."""
    w = weights or AlignmentWeights()
    schema_pairs = align_by_schema(plan_left, plan_right).pairs

    roles_right: dict[str, list[str]] = {}
    for role in plan_right.roles:
        roles_right.setdefault(role.role_name, []).append(role.object_ref)

    role_anchors: list[tuple[str, str, str]] = []
    used_right: set[str] = set()
    for role in plan_left.roles:
        for cand in roles_right.get(role.role_name, ()):
            if cand not in used_right:
                role_anchors.append((role.role_name, role.object_ref, cand))
                used_right.add(cand)
                break

    left_tid = _primary_target_node(plan_left, target_left)
    right_tid = _primary_target_node(plan_right, target_right)
    left_shape = plan_left.stmts[left_tid].stmt.shape
    right_shape = plan_right.stmts[right_tid].stmt.shape

    lgg, theta_left, theta_right = anti_unify_shapes(left_shape, right_shape)

    all_pairs = tuple(dict.fromkeys(
        list(schema_pairs)
        + [(la, rb) for _, la, rb in role_anchors]
        + [(left_tid, right_tid)]
    ))
    score = (
        len(schema_pairs) * w.schema_weight
        + len(role_anchors) * w.role_weight
        + w.shape_weight
    )
    alignment = Alignment(
        pairs=all_pairs,
        score=score,
        role_anchors=tuple(role_anchors),
        weights={
            "schema_weight": w.schema_weight,
            "role_weight": w.role_weight,
            "shape_weight": w.shape_weight,
        },
    )
    return PlanLGG(
        alignment=alignment,
        lgg=lgg,
        theta_left=theta_left,
        theta_right=theta_right,
    )


@dataclass(frozen=True)
class MergedPlan:
    """Result of a typed merge with conflict obligations."""

    plan: Plan
    obligations: tuple[Shape, ...]
    aligned_pairs: tuple[tuple[str, str], ...]


def merge_plans(
    plan_left: Plan,
    plan_right: Plan,
    alignment: Alignment | PlanLGG,
) -> MergedPlan:
    """Typed merge of two aligned plans; sort clashes raise SortClashError and
    regime/constraint mismatches emit LawHolds obligations."""
    aln = alignment.alignment if isinstance(alignment, PlanLGG) else alignment
    merged = Plan(f"merged-{plan_left.id}-{plan_right.id}")
    obligations: list[Shape] = []

    for left_id, right_id in aln.pairs:
        left_node = plan_left.stmts.get(left_id)
        right_node = plan_right.stmts.get(right_id)
        if left_node is None or right_node is None:
            continue
        ls, rs = left_node.stmt.shape, right_node.stmt.shape
        if ls.sort and rs.sort and ls.sort != rs.sort:
            raise SortClashError(
                f"hard sort clash on aligned pair ({left_id!r}, {right_id!r}): "
                f"{ls.sort!r} vs {rs.sort!r}"
            )
        if ls.regime != rs.regime or ls != rs:
            obligations.append(Shape(
                "LawHolds",
                (Const(left_id), Const(right_id)),
                sort="Prop",
                regime="blend",
            ))

    for prefix, src in (("left", plan_left), ("right", plan_right)):
        for nid, node in src.stmts.items():
            merged.add_stmt(StmtNode(
                f"{prefix}:{nid}",
                node.stmt,
                layer=Layer.SPECULATIVE,
                provenance=node.provenance,
            ))
        for role in src.roles:
            merged.roles.append(Role(f"{prefix}:{role.object_ref}", role.role_name, role.annotation))

    for idx, obl in enumerate(obligations):
        merged.add_stmt(StmtNode(
            f"merge-obl-{idx}",
            Stmt(shape=obl),
            layer=Layer.SPECULATIVE,
        ))
    return MergedPlan(
        plan=merged,
        obligations=tuple(obligations),
        aligned_pairs=aln.pairs,
    )


def align_by_schema(plan_a: Plan, plan_b: Plan) -> Alignment:
    """Typed graph alignment seeded by schema identity."""
    by_schema_b: dict[str, list[str]] = {}
    for inst in plan_b.insts.values():
        by_schema_b.setdefault(inst.schema_ref, []).append(inst.id)
    pairs = []
    for inst in plan_a.insts.values():
        cands = by_schema_b.get(inst.schema_ref, [])
        if cands:
            pairs.append((inst.id, cands[0]))
    return Alignment(tuple(pairs), score=float(len(pairs)))


class _AntiUnifier:
    """Per-call first-order least-general generalizer with shared-pair memoization."""

    def __init__(
        self,
        prefix: str = "?U",
        reserved_names: set[str] | None = None,
    ) -> None:
        self._prefix = prefix
        self._idx = 0
        self._reserved_names = set(reserved_names or ())
        self._memo: dict[tuple[Term, Term], Var] = {}
        self.sa: dict[str, Term] = {}
        self.sb: dict[str, Term] = {}

    def _fresh_hole(self, a: Term, b: Term) -> Var:
        key = (a, b)
        existing = self._memo.get(key)
        if existing is not None:
            return existing
        while True:
            self._idx += 1
            name = f"{self._prefix}{self._idx}"
            if name not in self._reserved_names:
                self._reserved_names.add(name)
                break
        hole = Var(name)
        self._memo[key] = hole
        self.sa[hole.name] = a
        self.sb[hole.name] = b
        return hole

    def unify_terms(self, a: Term, b: Term) -> Term:
        if a == b:
            return a
        if (isinstance(a, App) and isinstance(b, App)
                and a.head == b.head and len(a.args) == len(b.args)):
            args = tuple(self.unify_terms(x, y) for x, y in zip(a.args, b.args))
            return App(a.head, args)
        if (isinstance(a, Binder) and isinstance(b, Binder)
                and a.kind == b.kind and a.body is not None and b.body is not None):
            return Binder(a.kind, self.unify_terms(a.body, b.body))
        return self._fresh_hole(a, b)


def anti_unify(a: Term, b: Term) -> tuple[Term, dict, dict]:
    """Least-general generalization; genuinely-different heads stay free
    variables mapped cleanly by hole name in both substitutions."""
    au = _AntiUnifier(reserved_names=_variable_names(a) | _variable_names(b))
    lgg = au.unify_terms(a, b)
    return lgg, au.sa, au.sb


def _variable_names(term: Term) -> set[str]:
    if isinstance(term, Var):
        return {term.name}
    if isinstance(term, App):
        return set().union(*(_variable_names(arg) for arg in term.args))
    if isinstance(term, Binder) and term.body is not None:
        return _variable_names(term.body)
    return set()


def anti_unify_shapes(a: Shape, b: Shape) -> tuple[Shape, dict, dict]:
    """Generalize shape arguments while preserving their typed outer signature.

    ``Shape.head``, ``sort``, and ``regime`` are not substitution positions, so
    disagreements in those fields cannot be represented by this shape language.
    Reject them rather than returning a purported generalization that cannot
    instantiate back to either input.
    """
    if a.head != b.head:
        raise ValueError(f"cannot generalize differing shape heads: {a.head!r}, {b.head!r}")
    if a.sort != b.sort:
        raise ValueError(f"cannot generalize differing shape sorts: {a.sort!r}, {b.sort!r}")
    if a.regime != b.regime:
        raise ValueError(
            f"cannot generalize differing shape regimes: {a.regime!r}, {b.regime!r}")
    if len(a.args) != len(b.args):
        raise ValueError(
            f"cannot generalize shape arities {len(a.args)} and {len(b.args)}")

    left_names = set().union(*(_variable_names(arg) for arg in a.args))
    right_names = set().union(*(_variable_names(arg) for arg in b.args))
    au = _AntiUnifier(reserved_names=left_names | right_names)
    args = tuple(au.unify_terms(left, right) for left, right in zip(a.args, b.args))
    return Shape(a.head, args, regime=a.regime, sort=a.sort), au.sa, au.sb


def score_alignment(compression_gain: float, schema_complexity: float,
                    expected_obligation_cost: float) -> float:
    """score = compression gain − schema complexity − obligation cost."""
    return compression_gain - schema_complexity - expected_obligation_cost


# --- Blending as pushout ---

class BlendRejected(ValueError):
    pass


@dataclass
class BlendResult:
    merged: list[str]
    obligations: list[Shape]


def blend(common: list[str], only_a: list[str], only_b: list[str],
          sort_a: dict[str, str], sort_b: dict[str, str],
          equations: list[tuple[str, str, bool]]) -> BlendResult:
    """Pushout P1 ← K → P2; failed role laws become obligations, hard sort
    conflicts reject the blend outright."""
    shared = set(only_a) & set(only_b)
    for obj in shared:
        sa, sb = sort_a.get(obj, ""), sort_b.get(obj, "")
        if sa and sb and sa != sb:
            raise BlendRejected(f"hard sort conflict on {obj!r}: {sa} vs {sb}")
    obls = [Shape(f"law-holds-{o}", (), regime="blend") for o, _, holds in equations if not holds]
    return BlendResult(list(common) + list(only_a) + list(only_b), obls)


# --- Representation change as signature morphism ---

@dataclass(frozen=True)
class SignatureMorphism:
    sort_map: dict[str, str]
    op_map: dict[str, str]

    def transport_shape(self, shape: Shape) -> Shape:
        return Shape(self.op_map.get(shape.head, shape.head), shape.args,
                     regime=shape.regime,
                     sort=self.sort_map.get(shape.sort, shape.sort))

    def transport_schema(self, schema_id: str, premises: list[Shape],
                         conclusion: Shape) -> tuple[list[Shape], Shape, list[Shape]]:
        """Returns (transported premises, transported conclusion, preservation
        obligations for laws not automatically preserved)."""
        pre = [self.transport_shape(p) for p in premises]
        con = self.transport_shape(conclusion)
        obls = [Shape(f"preserves-{schema_id}", (), regime="morphism")]
        return pre, con, obls


# --- Obstruction inversion ---

@dataclass(frozen=True)
class FailureCertificate:
    attempted_schema: str
    failed_condition: str
    context: str
    witness_slot: str = ""


@dataclass(frozen=True)
class BarrierConjecture:
    shape: Shape
    witness_slot: str
    supporting_certificates: tuple[FailureCertificate, ...] = ()


def propose_barrier(certs: list[FailureCertificate]) -> BarrierConjecture | None:
    """Given a family sharing schema+condition across contexts, propose a
    barrier conjecture with an unfilled witness slot."""
    if not certs:
        return None
    first = certs[0]
    if not all(c.attempted_schema == first.attempted_schema
               and c.failed_condition == first.failed_condition for c in certs):
        return None
    return BarrierConjecture(
        Shape(f"Barrier-{first.attempted_schema}-{first.failed_condition}", (),
              regime="obstruction"),
        witness_slot=first.witness_slot or "witness",
        supporting_certificates=tuple(certs))
