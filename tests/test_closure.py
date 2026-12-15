"""Tests for recursive evidence closure, refutation propagation, and certificate replay."""
import pytest

from tpps.adapters.kernel import replay_evidence
from tpps.core.certificates import CertificateRecord, CertificateStatus, VerifiedCertificate
from tpps.core.closure import EvidenceClosure
from tpps.core.evidence import Certified, Evidence, Formal, Reviewed
from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
from tpps.core.schema import (
    Condition, CondTag, MethodSchema, SchemaRegistry, TrustRecord, TrustStatus,
)
from tpps.core.stmt import Shape, Stmt
from tpps.core.trust import TrustDecision
from tpps.reasoning.transform import Bypass


def _registry(*schema_ids: str) -> SchemaRegistry:
    registry = SchemaRegistry(allow_fixture_schemas=True)
    for schema_id in schema_ids:
        registry.register(MethodSchema(
            id=schema_id,
            premises=[Shape("Premise")],
            conclusion=Shape("Conclusion"),
            conditions=[Condition(CondTag.S, "shape")],
            checker=lambda _ctx: True,
            condition_checkers={"shape": lambda _ctx: True},
            elaborator="elaborate",
            soundness_theorem="sound",
        ))
        registry.promote(
            schema_id,
            decision=TrustDecision(TrustStatus.FIXTURE, "closure test fixture"),
        )
    return registry


def _plan(*, include_alternative: bool = True) -> Plan:
    plan = Plan("closure")
    plan.add_stmt(StmtNode("premise", Stmt(shape=Shape("Premise")),
                           evidence=Evidence(
                               certified=Certified.CERTIFIED,
                               reviewed=Reviewed.INDEPENDENT)))
    plan.add_stmt(StmtNode("alternative", Stmt(shape=Shape("Premise")),
                           evidence=Evidence(
                               formal=Formal.KERNEL,
                               reviewed=Reviewed.INDEPENDENT,
                               env_hash="env-001")))
    plan.add_stmt(StmtNode("target", Stmt(shape=Shape("Conclusion"))))
    plan.add_inst(MethodInstance("derive", "derive", ["premise"], "target"))
    if include_alternative:
        plan.add_inst(MethodInstance("alternative-derive", "derive",
                                     ["alternative"], "target"))
    return plan


def test_fixture_schema_does_not_create_formal_evidence():
    closure = EvidenceClosure(_plan(), _registry("derive"))
    result = closure.close_plan()

    assert result.evidence["target"].reviewed == Reviewed.NONE
    assert result.evidence["target"].certified == Certified.NONE
    assert result.evidence["target"].formal == Formal.NONE
    assert result.support["target"] == {"target", "premise", "alternative"}


def test_fixture_trust_record_cannot_inject_kernel_evidence():
    registry = _registry("derive")
    registry.schemas["derive"].trust = TrustRecord(
        status=TrustStatus.FIXTURE,
        evidence=Evidence(formal=Formal.KERNEL, env_hash="forged-env"),
    )
    result = EvidenceClosure(_plan(include_alternative=False), registry).close_plan()
    assert result.evidence["target"].formal is Formal.NONE


def test_kernel_refuted_support_is_poisoned_but_alternative_remains():
    plan = _plan()
    plan.stmts["premise"].counter_evidence = Evidence(
        formal=Formal.KERNEL, env_hash="env-001")
    closure = EvidenceClosure(plan, _registry("derive"))

    result = closure.close_plan()

    assert result.evidence["target"].formal == Formal.NONE
    assert "alternative" in result.support["target"]
    assert "premise" not in result.support["target"]


def test_inconsistent_flagged_when_support_is_refuted():
    plan = _plan(include_alternative=False)
    plan.stmts["premise"].counter_evidence = Evidence(
        formal=Formal.KERNEL, env_hash="env-001")
    closure = EvidenceClosure(plan, _registry("derive"))

    result = closure.close_plan()

    assert result.evidence["target"].formal == Formal.NONE
    assert "premise" in result.refuted
    assert "target" in result.inconsistent


def test_inconsistent_propagates_transitively_to_target():
    plan = Plan("chain-inconsistent")
    plan.add_stmt(StmtNode(
        "C",
        Stmt(shape=Shape("Premise")),
        evidence=Evidence(formal=Formal.KERNEL, env_hash="env-001"),
        counter_evidence=Evidence(formal=Formal.KERNEL, env_hash="env-001"),
    ))
    plan.add_stmt(StmtNode("B", Stmt(shape=Shape("Conclusion"))))
    plan.add_stmt(StmtNode("A", Stmt(shape=Shape("Conclusion"))))
    plan.add_inst(MethodInstance("i-cb", "derive", ["C"], "B"))
    plan.add_inst(MethodInstance("i-ba", "derive", ["B"], "A"))

    result = EvidenceClosure(plan, _registry("derive")).close_plan()

    assert "C" in result.refuted
    assert {"B", "A"}.issubset(result.inconsistent)


def test_invalidation_recomputes_cached_node_evidence():
    plan = _plan(include_alternative=False)
    plan.stmts["target"].evidence = Evidence(certified=Certified.CERTIFIED)
    closure = EvidenceClosure(plan, _registry("derive"))
    assert closure.close_node("target")[0].certified == Certified.CERTIFIED

    plan.stmts["target"].evidence = Evidence(reviewed=Reviewed.INDEPENDENT)
    closure.invalidate("target")
    assert closure.close_node("target")[0].reviewed == Reviewed.INDEPENDENT


def test_speculative_instances_do_not_contribute_closure():
    plan = _plan()
    plan.insts["derive"].layer = Layer.SPECULATIVE
    plan.insts["alternative-derive"].layer = Layer.SPECULATIVE
    closure = EvidenceClosure(plan, _registry("derive"))

    assert closure.close_node("target")[0] == plan.stmts["target"].evidence


def test_obligation_evidence_is_required_by_derivation():
    plan = _plan(include_alternative=False)
    plan.add_stmt(StmtNode("obligation", Stmt(shape=Shape("Premise"))))
    plan.insts["derive"].obligations.append("obligation")
    closure = EvidenceClosure(plan, _registry("derive"))

    result = closure.close_plan()

    assert result.evidence["target"].reviewed == Reviewed.NONE
    assert "obligation" in result.support["target"]


def test_cycle_is_reported_and_remains_open():
    plan = _plan(include_alternative=False)
    plan.insts["derive"].premises = ["target"]
    closure = EvidenceClosure(plan, _registry("derive"))

    result = closure.close_plan()

    assert result.evidence["target"].formal == Formal.NONE
    assert any("cycle" in diagnostic for diagnostic in result.diagnostics)


def test_unverified_artifact_reference_cannot_promote_kernel_trust():
    reg = SchemaRegistry()
    reg.register(MethodSchema(
        id="sound-rule",
        premises=[Shape("Premise")],
        conclusion=Shape("Conclusion"),
        conditions=[Condition(CondTag.S, "shape")],
        checker=lambda _ctx: True,
        elaborator="elaborate",
        soundness_theorem="sound",
    ))
    # Promote via explicit TrustDecision
    with pytest.raises(ValueError, match="independent replay adapter"):
        reg.promote(
            "sound-rule",
            decision=TrustDecision(
                TrustStatus.KERNEL_VERIFIED,
                "verified in Lean 4",
                artifact_ref="artifact-lean4-123",
            ),
        )
    assert reg.schemas["sound-rule"].trust.status is TrustStatus.CANDIDATE


def test_closure_through_bypass_transform():
    plan = Plan("bypass-plan")
    plan.add_stmt(StmtNode("src", Stmt(shape=Shape("From", ())),
                           evidence=Evidence(formal=Formal.KERNEL, env_hash="env-001")))
    bp = Bypass(Shape("From", ()), Shape("To", ()), blame="claim-drift")
    res = bp.apply(plan)
    assert res is not None

    reg = SchemaRegistry()
    closure = EvidenceClosure(plan, reg)
    result = closure.close_plan()

    # Cast target remains open while implication obligation is open
    assert result.evidence["cast-To"].formal == Formal.NONE

    # Discharging the obligation closes the cast target
    plan.stmts[res.obligations[0]].evidence = Evidence(
        formal=Formal.KERNEL, env_hash="env-001")
    closure.invalidate(res.obligations[0])
    ev, sup = closure.close_node("cast-To")
    assert ev.formal == Formal.KERNEL
    assert "src" in sup


def test_certificates_data_model_and_evidence():
    candidate_cert = CertificateRecord(
        certificate_id="cert-1",
        procedure="polyinterp",
        verifier_id="poly-verifier",
        status=CertificateStatus.CANDIDATE,
    )
    assert not candidate_cert.is_verified
    assert candidate_cert.to_evidence().certified == Certified.NONE

    verified_cert = CertificateRecord(
        certificate_id="cert-2",
        procedure="polyinterp",
        verifier_id="poly-verifier",
        verifier_version="1.0.0",
        artifact_ref="art-poly",
        status=CertificateStatus.VERIFIED,
        payload={"coefficients": [1, 2], "decreasing": True},
    )
    assert not verified_cert.is_verified
    with pytest.raises(ValueError, match="failed independent re-check"):
        verified_cert.to_evidence()
    with pytest.raises(ValueError, match="valid rechecked record"):
        VerifiedCertificate(
            "polyinterp", "1.0.0", "art-poly").to_evidence()

    malformed_cert = CertificateRecord(
        certificate_id="cert-bad",
        procedure="polyinterp",
        verifier_id="poly-verifier",
        verifier_version="1.0.0",
        artifact_ref="art-bad",
        status=CertificateStatus.VERIFIED,
        payload={"coefficients": [], "decreasing": True},
    )
    with pytest.raises(ValueError, match="failed independent re-check"):
        malformed_cert.to_evidence()


def test_replay_evidence_keeps_formal_and_certified_independent():
    # Procedure replay produces certified evidence only
    cert = CertificateRecord(
        certificate_id="cert-lpo",
        procedure="lpo",
        verifier_id="lpo-verifier",
        verifier_version="1",
        artifact_ref="art-lpo",
        status=CertificateStatus.VERIFIED,
        payload={"precedence": {"f": "g"}, "status": "oriented"},
    )
    ev_cert = replay_evidence(cert_record=cert)
    assert ev_cert.certified == Certified.NONE
    assert ev_cert.formal == Formal.NONE

