"""Lean 4 kernel integration boundary.

Real kernel calls need a pinned Lean 4 + mathlib revision; this module pins
the interface shape (env-hash, artifact refs, certificate re-checking) so the
included mock adapter can be used for deterministic tests and replaced by
RPC/CLI integration.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Callable

from tpps.core.certificates import CertificateRecord, CertificateStatus
from tpps.core.evidence import Evidence

ENV_HASH = "mock-env-hash-0000"  # deterministic test environment identifier


@dataclass(frozen=True)
class KernelArtifact:
    system: str  # e.g. "lean4+mathlib"
    env_hash: str
    ref: str
    is_mock: bool = False


@dataclass(frozen=True)
class Certificate:
    procedure: str  # lpo | polyinterp | domain-calculus | symbolic-regularity | asymptotics
    payload: dict
    version: str = "1"


_RECHECKERS: dict[str, Callable[[Certificate], bool]] = {}
RECHECKERS = MappingProxyType(_RECHECKERS)


def has_rechecker(procedure: str) -> bool:
    return procedure in _RECHECKERS


def recheck(cert: Certificate) -> bool:
    """Re-check a certificate only when an exact verifier is registered."""
    fn = _RECHECKERS.get(cert.procedure)
    if fn is None:
        return False
    return fn(cert)


def recheck_certificate_record(record: CertificateRecord) -> bool:
    """Re-run the registered verifier over a stored certificate payload."""
    return (
        isinstance(record, CertificateRecord)
        and record.status is CertificateStatus.VERIFIED
        and bool(record.certificate_id.strip())
        and bool(record.verifier_id.strip())
        and bool(record.verifier_version.strip())
        and bool(record.artifact_ref.strip())
        and isinstance(record.payload, dict)
        and recheck(Certificate(
            record.procedure, record.payload, record.verifier_version))
    )


@dataclass
class KernelInterface:
    """Mock kernel: pass/fail + artifact hash."""

    env_hash: str = ENV_HASH
    theorems: dict[str, bool] = field(default_factory=dict)
    elaborators: dict[str, Callable] = field(default_factory=dict)
    erasure_map: dict[str, str] = field(default_factory=dict)  # schema -> kernel decl

    def check_theorem(self, ref: str) -> tuple[bool, KernelArtifact]:
        ok = self.theorems.get(ref, False)
        is_mock = self.env_hash == ENV_HASH or self.env_hash.startswith("mock-")
        return ok, KernelArtifact("lean4+mathlib", self.env_hash, ref, is_mock=is_mock)

    def elaborate(self, schema_id: str, prem_proofs: list[str],
                  obl_proofs: list[str], certs: list[Certificate]) -> str:
        fn = self.elaborators.get(schema_id)
        if fn is None:
            return f"(by {schema_id} {' '.join(prem_proofs)} {' '.join(obl_proofs)})"
        return fn(prem_proofs, obl_proofs, certs)

    def discharge_batch(self, stmts: list[str]) -> dict[str, bool]:
        """Batch obligation discharge."""
        return {s: False for s in stmts}


def replay_evidence(
    cert_record: CertificateRecord | None = None,
) -> Evidence:
    """Return evidence from a verified certificate.

    ``KernelArtifact`` is an output reference, not proof that replay ran or
    succeeded. Kernel evidence remains unavailable until a replay adapter
    returns independently checked replay evidence.
    """
    if cert_record is not None and recheck_certificate_record(cert_record):
        return cert_record.to_evidence()
    return Evidence()

