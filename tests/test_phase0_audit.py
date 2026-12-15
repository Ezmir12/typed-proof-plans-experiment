"""Phase 0 audit: the checker must enforce schema signatures.

For rewriting schemas, malformed premises, absent obligations, and
unverified certificate names must be rejected. Schemas whose structural
conditions still lack validators also fail closed.
"""
import pytest

from tpps.adapters.kernel import has_rechecker
from tpps.core import typecheck as T
from tpps.core.certificates import CertificateRecord, CertificateStatus
from tpps.core.plan import MethodInstance, Plan, StmtNode
from tpps.core.schema import CondTag
from tpps.core.stmt import Const, Shape, Stmt, Var
from tpps.domains import rewriting as RW
from tpps.examples import example_registry

REG = example_registry()

WITH_PREMS = [sid for sid in RW.SCHEMA_IDS if REG.schemas[sid].premises]
WITH_CERTS = [sid for sid in RW.SCHEMA_IDS
              if any(c.tag is CondTag.C for c in REG.schemas[sid].conditions)]
WITH_OBLS = [sid for sid in RW.SCHEMA_IDS
             if REG.schemas[sid].obligation_templates]
def _procedure(predicate_ref: str) -> str:
    return {
        "lpo-oriented": "lpo",
        "poly-decreasing": "polyinterp",
        "no-overlap": "critical-pairs",
    }.get(predicate_ref, predicate_ref)


FULLY_VALIDATED = [
    sid for sid in RW.SCHEMA_IDS
    if all(
        condition.tag is not CondTag.S
        or condition.predicate_ref in REG.schemas[sid].condition_checkers
        for condition in REG.schemas[sid].conditions
    )
    and all(
        condition.tag is not CondTag.C
        or has_rechecker(_procedure(condition.predicate_ref))
        for condition in REG.schemas[sid].conditions
    )
]


def _verified_certificates(plan: Plan) -> dict[str, CertificateRecord]:
    records = {}
    for inst in plan.insts.values():
        schema = REG.schemas[inst.schema_ref]
        for condition in schema.conditions:
            if condition.tag is not CondTag.C:
                continue
            certificate_id = f"cert-{condition.predicate_ref}"
            procedure = _procedure(condition.predicate_ref)
            payloads = {
                "lpo": {
                    "precedence": {"f": 2, "g": 1},
                    "pairs": [{
                        "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                        "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                    }],
                },
                "polyinterp": {
                    "interpretations": {
                        "f": {"arity": 1, "terms": {"0": 2}},
                        "g": {"arity": 1, "terms": {"0": 1}},
                    },
                    "pairs": [{
                        "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                        "rhs": {"kind": "App", "head": "g", "args": [{"kind": "Var", "name": "x"}]},
                    }],
                },
                "asymptotics": {
                    "numerator_degree": 0,
                    "denominator_degree": 2,
                    "leading_a": 1,
                    "leading_b": 1,
                },
                "domain-calculus": {"a": [0, 0], "r": 1, "b": [0, 0], "R": 2},
                "symbolic-regularity": {"order_f": 2, "order_h": 1},
                "critical-pairs": {
                    "rules": [{
                        "lhs": {"kind": "App", "head": "f", "args": [{"kind": "Var", "name": "x"}]},
                        "rhs": {"kind": "Var", "name": "x"},
                    }],
                },
            }
            records[certificate_id] = CertificateRecord(
                certificate_id=certificate_id,
                procedure=procedure,
                verifier_id="test-verifier",
                verifier_version="1",
                artifact_ref=f"fixture://{certificate_id}",
                status=CertificateStatus.VERIFIED,
                payload=payloads.get(procedure, {}),
            )
    return records


def _contract_plan(sid: str, drop_premise=False, wrong_premise=False,
                   drop_obls=False, drop_certs=False) -> Plan:
    schema = REG.schemas[sid]
    plan = Plan(f"audit-{sid}")
    prems = schema.premises if not drop_premise else schema.premises[:-1]
    prem_ids = []
    for i, shape in enumerate(prems):
        if wrong_premise and i == 0:
            shape = Shape("Bogus", shape.args)
        plan.add_stmt(StmtNode(f"p{i}", Stmt(shape=shape)))
        prem_ids.append(f"p{i}")
    plan.add_stmt(StmtNode("c", Stmt(shape=schema.conclusion)))
    obl_ids = []
    for i, shape in enumerate([] if drop_obls else schema.obligation_templates):
        plan.add_stmt(StmtNode(f"o{i}", Stmt(shape=shape)))
        obl_ids.append(f"o{i}")
    certs = [] if drop_certs else [
        f"cert-{c.predicate_ref}"
        for c in schema.conditions if c.tag is CondTag.C]
    plan.add_inst(MethodInstance("e", sid, prem_ids, "c",
                                 obligations=obl_ids, certificates=certs))
    if sid == "FiniteActiveDomainSaturation":
        plan.metadata["mm2_rules"] = RW.plan_a_rules()
        plan.metadata["active_domain"] = (Const("S0"), Const("refuted"))
        plan.metadata["initial_state"] = ()
    elif sid == "OneWayDeleteSaturation":
        plan.metadata["mm2_rules"] = RW.plan_c_rules()
        plan.metadata["active_domain"] = (Const("reopened"),)
        plan.metadata["initial_state"] = ()
    return plan


def test_wfmeasure_rejects_decreases_only():
    """Decreases without WF(O) must not satisfy WFMeasure, even though the
    old single-premise registration wrongly accepted exactly this plan."""
    plan = Plan("wfmeasure-decreases-only")
    plan.add_stmt(StmtNode("d", Stmt(shape=Shape("Decreases", (Var("R"),)))))
    plan.add_stmt(StmtNode("t", Stmt(shape=Shape("Terminates", (Var("R"),)))))
    plan.add_inst(MethodInstance("e", "WFMeasure", ["d"], "t"))
    assert T.check_plan(plan, REG).ok is False


def test_wfmeasure_full_contract_accepted():
    plan = _contract_plan("WFMeasure")
    assert T.check_plan(
        plan, REG, verified_certificates=_verified_certificates(plan)
    ).ok, T.check_plan(plan, REG).diagnostic


@pytest.mark.parametrize("sid", WITH_PREMS)
def test_missing_premise_rejected(sid):
    assert T.check_plan(_contract_plan(sid, drop_premise=True), REG).ok is False


@pytest.mark.parametrize("sid", WITH_PREMS)
def test_wrong_premise_shape_rejected(sid):
    assert T.check_plan(_contract_plan(sid, wrong_premise=True), REG).ok is False


@pytest.mark.parametrize("sid", WITH_OBLS)
def test_missing_obligation_rejected(sid):
    assert T.check_plan(_contract_plan(sid, drop_obls=True), REG).ok is False


@pytest.mark.parametrize("sid", WITH_CERTS)
def test_missing_certificate_rejected(sid):
    assert T.check_plan(_contract_plan(sid, drop_certs=True), REG).ok is False


@pytest.mark.parametrize("sid", RW.SCHEMA_IDS)
def test_full_contract_accepted(sid):
    plan = _contract_plan(sid)
    report = T.check_plan(
        plan, REG, verified_certificates=_verified_certificates(plan))
    assert report.ok, report.diagnostic


def test_open_obligations_are_still_well_typed():
    """Obligation nodes present but undischarged: accepted as well-typed."""
    plan = _contract_plan("WFMeasure")
    report = T.check_plan(
        plan, REG, verified_certificates=_verified_certificates(plan))
    assert report.ok
    assert plan.stmts["o0"].evidence.formal.name == "NONE"
