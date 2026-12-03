"""Well-typed + well-scoped checker. Pure/idempotent."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from .certificates import CertificateRecord
from .plan import Layer, MethodInstance, Plan
from .schema import CondTag, SchemaRegistry
from .stmt import CheckKind, CheckResult, Shape, Stmt, run_check, unify_exact


@dataclass
class InstanceReport:
    inst_id: str
    # Four sub-conditions:
    premises_instantiate: bool = False
    conclusion_subsumed: bool = False
    side_conditions_certified: bool = False
    obligations_present: bool = False
    # Which of the four shape checks fired per condition.
    checks_fired: list[CheckResult] = field(default_factory=list)
    failed_conditions: list[str] = field(default_factory=list)
    diagnostic: str = ""

    @property
    def ok(self) -> bool:
        return (self.premises_instantiate and self.conclusion_subsumed
                and self.side_conditions_certified and self.obligations_present)


@dataclass
class PlanReport:
    ok: bool
    instances: list[InstanceReport] = field(default_factory=list)
    graph_errors: list[str] = field(default_factory=list)
    scope_errors: list[str] = field(default_factory=list)
    committed_cycle: list[str] | None = None
    diagnostic: str = ""


def _shapes(plan: Plan, ids: list[str]) -> list[Stmt]:
    return [plan.stmts[i].stmt for i in ids]


def check_instance(plan: Plan, inst: MethodInstance, registry: SchemaRegistry,
                   verified_certificates: Mapping[str, CertificateRecord] | None = None
                   ) -> InstanceReport:
    """Well-typedness check. Pure: never mutates the plan."""
    rep = InstanceReport(inst_id=inst.id)
    missing = []
    if inst.conclusion not in plan.stmts:
        missing.append(f"conclusion {inst.conclusion!r}")
    missing.extend(
        f"premise {node_id!r}" for node_id in inst.premises
        if node_id not in plan.stmts
    )
    missing.extend(
        f"obligation {node_id!r}" for node_id in inst.obligations
        if node_id not in plan.stmts
    )
    if missing:
        rep.diagnostic = "missing plan references: " + ", ".join(missing)
        return rep
    if inst.schema_ref not in registry.schemas:
        rep.diagnostic = f"unknown schema {inst.schema_ref!r}"
        return rep
    schema = registry.schemas[inst.schema_ref]
    if getattr(schema, "is_transform", False):
        rep.diagnostic = "plan transforms must use TransformRecord values"
        return rep
    if len(inst.premises) != len(schema.premises):
        rep.diagnostic = f"arity mismatch: {len(inst.premises)} vs {len(schema.premises)}"
        return rep

    # (1) premises are instances of Φᵢ under a common σ.
    subst: dict = {}
    ok = True
    regimes = getattr(registry, "regimes", None) or _trivial_regimes()
    for pat, pid in zip(schema.premises, inst.premises):
        target = plan.stmts[pid].stmt.shape
        r = run_check(CheckKind.SPECIALIZE, pat, target, regimes)
        rep.checks_fired.append(r)
        if not r.ok:
            ok = False
            break
        for k, v in r.subst.items():
            if k in subst and subst[k] != v:
                ok = False
                break
            subst[k] = v
    rep.premises_instantiate = ok
    if rep.premises_instantiate and inst.substitution:
        if any(subst.get(name) != value
               for name, value in inst.substitution.items()):
            rep.premises_instantiate = False
            rep.diagnostic = "stored substitution conflicts with inferred substitution"
        else:
            for name, value in inst.substitution.items():
                if name in subst and subst[name] != value:
                    rep.premises_instantiate = False
                    rep.diagnostic = "stored substitution conflicts with inferred substitution"
                    break
                subst[name] = value

    # (2) conclusion subsumed by Ψσ (regime-aware).
    concl_shape = plan.stmts[inst.conclusion].stmt.shape
    instantiated = schema.conclusion.instantiate(subst)
    r2 = run_check(CheckKind.SUBSUME, instantiated, concl_shape, regimes)
    rep.checks_fired.append(r2)
    rep.conclusion_subsumed = r2.ok

    # (3) every side condition (structural [S] and certified [C]) holds.
    rules = plan.metadata.get("mm2_rules") if hasattr(plan, "metadata") else None
    checker_context = {
        "substitution": subst,
        "premises": _shapes(plan, inst.premises),
        "obligations": _shapes(plan, inst.obligations),
        "conclusion": concl_shape,
        "rules": rules,
        "active_domain": plan.metadata.get("active_domain"),
        "initial_state": plan.metadata.get("initial_state"),
        "conditions": list(schema.conditions),
    }
    certificates = verified_certificates or {}
    condition_results: list[bool] = []
    for condition in schema.conditions:
        if condition.tag is CondTag.S:
            checker = schema.condition_checkers.get(condition.predicate_ref)
            condition_results.append(
                checker is not None and bool(checker(checker_context)))
        elif condition.tag is CondTag.C:
            expected_procedure = _certificate_procedure(condition.predicate_ref)
            condition_results.append(any(
                certificate_id in certificates
                and _verified_certificate_matches(
                    certificates[certificate_id], certificate_id, expected_procedure)
                for certificate_id in inst.certificates
            ))
        elif condition.tag is CondTag.OBL:
            expected = [
                template.instantiate(subst)
                for template in schema.obligation_templates
                if template.head == condition.predicate_ref
            ]
            actual = _shapes(plan, inst.obligations)
            condition_results.append(bool(expected) and all(
                any(_shape_matches(shape, stmt.shape) for stmt in actual)
                for shape in expected
            ))
        else:
            condition_results.append(False)
        if not condition_results[-1]:
            rep.failed_conditions.append(condition.predicate_ref)
    checker_ok = schema.checker is not None and bool(schema.checker(checker_context))
    if not checker_ok and not rep.failed_conditions:
        rep.failed_conditions.append("schema-checker")
    rep.side_conditions_certified = checker_ok and all(condition_results)

    # (4) every obligation template instantiated by σ is present in obl.
    actual_obligations = [plan.stmts[o].stmt.shape for o in inst.obligations]
    expected_obligations = [
        template.instantiate(subst) for template in schema.obligation_templates
    ]
    rep.obligations_present = all(
        any(_shape_matches(expected, actual)
            for actual in actual_obligations)
        for expected in expected_obligations
    )

    if rep.ok:
        rep.diagnostic = "ok"
    elif not rep.diagnostic:
        condition_detail = (
            f" failed_conditions={','.join(rep.failed_conditions)}"
            if rep.failed_conditions else ""
        )
        rep.diagnostic = (
            f"prem={rep.premises_instantiate} concl={rep.conclusion_subsumed} "
            f"certs={rep.side_conditions_certified} obls={rep.obligations_present}"
            f"{condition_detail}")
    return rep


def _trivial_regimes():
    from .sorts import RegimeOrder
    return RegimeOrder()


def _certificate_procedure(predicate_ref: str) -> str:
    return {
        "lpo-oriented": "lpo",
        "poly-decreasing": "polyinterp",
        "no-overlap": "critical-pairs",
        "critical-pairs-joinable": "critical-pairs",
    }.get(predicate_ref, predicate_ref)


def _verified_certificate_matches(
    record: CertificateRecord,
    certificate_id: str,
    expected_procedure: str,
) -> bool:
    from tpps.adapters.kernel import recheck_certificate_record

    return (
        isinstance(record, CertificateRecord)
        and record.certificate_id == certificate_id
        and record.procedure == expected_procedure
        and recheck_certificate_record(record)
    )


def _shape_matches(expected: Shape, actual: Shape) -> bool:
    return (
        expected.head == actual.head
        and expected.args == actual.args
        and expected.regime == actual.regime
        and expected.sort == actual.sort
    )


def check_well_scoped(plan: Plan) -> list[str]:
    """Eigenvariables must not escape their introducing scope."""
    errors = []
    # Map eigenvar expr -> introducer instance.
    intro: dict[str, str] = {}
    home_node: dict[str, str] = {}  # eigenvar expr -> node id that may carry it
    for node in plan.stmts.values():
        for e in node.stmt.context:
            if e.kind == "Eigenvar" and e.introduced_by:
                intro[e.expr] = e.introduced_by
                # introducer keys look like "<transform>-<node-id>"
                home_node[e.expr] = e.introduced_by.rsplit("-", 1)[-1]
    # Downstream closure of each instance: conclusion + everything reachable
    # forward through instances consuming it.
    downstream: dict[str, set[str]] = {}
    for inst in plan.insts.values():
        downstream.setdefault(inst.id, set()).add(inst.conclusion)
    changed = True
    while changed:
        changed = False
        for inst in plan.insts.values():
            for p in inst.premises:
                # find producer instance of p
                for prod in plan.insts.values():
                    if prod.conclusion == p and inst.id in downstream:
                        before = len(downstream[inst.id])
                        downstream[inst.id] |= downstream.get(prod.id, set())
                        changed = changed or len(downstream[inst.id]) != before
    for node in plan.stmts.values():
        for e in node.stmt.context:
            if e.kind == "Eigenvar" and e.expr in intro:
                home = home_node.get(e.expr, "")
                # The introducing node and its block siblings (e.g. the
                # TestPoint slot "testpoint-<home>") are in scope.
                if node.id == home or home in node.id.split("-"):
                    continue
                if node.id not in _forward_closure(plan, home):
                    errors.append(
                        f"eigenvariable {e.expr!r} introduced by {intro[e.expr]!r} "
                        f"escapes at node {node.id!r}")
    return errors


def _forward_closure(plan: Plan, inst_id: str) -> set[str]:
    seen = {inst_id}
    stack = [plan.insts[inst_id].conclusion] if inst_id in plan.insts else []
    while stack:
        cur = stack.pop()
        for inst in plan.insts.values():
            if cur in inst.premises and inst.id not in seen:
                seen.add(inst.id)
                stack.append(inst.conclusion)
    return seen


def check_plan(
    plan: Plan,
    registry: SchemaRegistry,
    *,
    verified_certificates: Mapping[str, CertificateRecord] | None = None,
) -> PlanReport:
    """Full check: well-typed + well-scoped + committed acyclicity. Pure."""
    graph_errors = plan.graph_errors()
    inst_reports = [
        check_instance(plan, i, registry, verified_certificates)
        for i in plan.insts.values()
    ]
    scope_errors = check_well_scoped(plan)
    cycle = plan.committed_cycle() if not graph_errors else None
    # Unpromoted schemas must not appear in committed derivations.
    trust_errors = []
    for inst in plan.insts.values():
        if inst.layer is Layer.COMMITTED and inst.schema_ref in registry.schemas:
            if not registry.usable_in_committed(inst.schema_ref):
                trust_errors.append(
                    f"unpromoted schema {inst.schema_ref!r} in committed instance {inst.id!r}")
    ok = (not graph_errors and all(r.ok for r in inst_reports) and not scope_errors
          and cycle is None and not trust_errors)
    instance_errors = [
        f"instance {report.inst_id!r}: {report.diagnostic}"
        for report in inst_reports if not report.ok and report.diagnostic
    ]
    diag = "; ".join(graph_errors + trust_errors + instance_errors)
    if cycle:
        diag += f" committed cycle: {' -> '.join(cycle)}"
    return PlanReport(ok=ok, instances=inst_reports, graph_errors=graph_errors,
                      scope_errors=scope_errors,
                      committed_cycle=cycle, diagnostic=diag)


def unify_shapes(a, b) -> dict | None:
    return unify_exact(a.term(), b.term())
