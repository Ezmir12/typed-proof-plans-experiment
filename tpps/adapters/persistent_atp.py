"""Adapter connecting Typed Proof Plans to the persistent-atp commit gate.

Translates TPPS plan changes into inert operation sequences, constructs
validated Proposal objects, submits them through the external CommitGate,
and propagates accepted commit provenance back into the plan.

Soundness invariant: The commit gate is the sole authority for creating
committed state. This adapter never writes to local journals directly.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
from typing import Any, Mapping

from tpps.adapters.lean_replay import LeanReplayArtifact, render_replay_source
from tpps.adapters.mathematics_ai_atp import LeanGoal
from tpps.core.evidence import Formal
from tpps.core.plan import Layer, Plan, Provenance


PERSISTENT_ATP_COMMIT = "2f3ac00ae4ced1f9a508df6bc0379fe97a152323"


class CommitGateRejectionError(RuntimeError):
    """Raised when the external CommitGate rejects a plan proposal."""

    def __init__(self, message: str, rejections: list[Any] | None = None) -> None:
        super().__init__(message)
        self.rejections = list(rejections or [])


@dataclass(frozen=True)
class InertOp:
    """Legacy internal TPPS inert graph operation descriptor.

    For `persistent-atp` CommitGate-compliant proposals (using `rel/src/dst/edge_id`,
    proof-scoped IDs, and canonical `GATE_LABELS`), use `plan_to_gate_proposal()`.
    """

    op: str  # "upsert_node" | "set_field" | "add_edge" | "remove_edge"
    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        d = {"op": self.op}
        d.update(self.payload)
        return d


@dataclass(frozen=True)
class PlanProposal:
    """Inert proposal offered to the external CommitGate."""

    proof_id: str
    actor: str
    worker_class: str
    ops: tuple[dict[str, Any], ...]
    base_revision: int | None = None
    lease_id: str | None = None
    fencing_token: int | None = None
    selected_move_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "proof_id": self.proof_id,
            "actor": self.actor,
            "worker_class": self.worker_class,
            "base_revision": self.base_revision,
            "lease_id": self.lease_id,
            "fencing_token": self.fencing_token,
            "ops": list(self.ops),
        }
        if self.selected_move_id is not None:
            payload["selected_move_id"] = self.selected_move_id
        return payload


def plan_to_inert_ops(plan: Plan) -> list[dict[str, Any]]:
    """Convert statement nodes, instances, and transforms into inert operations."""
    ops: list[dict[str, Any]] = []

    # 1. Statement nodes
    for nid, node in plan.stmts.items():
        ops.append({
            "op": "upsert_node",
            "label": "Statement",
            "id": nid,
            "fields": {
                "shape_head": node.stmt.shape.head,
                "sort": node.stmt.shape.sort,
                "regime": node.stmt.regime,
                "has_counter_evidence": node.counter_evidence.formal.name != "NONE",
            },
        })

    # 2. Method instances & structural edges
    for inst in plan.insts.values():
        ops.append({
            "op": "upsert_node",
            "label": "MethodInstance",
            "id": inst.id,
            "fields": {
                "schema_ref": inst.schema_ref,
                "layer": inst.layer.value,
                "is_committed": inst.layer is Layer.COMMITTED,
            },
        })
        # Edges from premises to instance
        for idx, prem_id in enumerate(inst.premises):
            ops.append({
                "op": "add_edge",
                "source": prem_id,
                "target": inst.id,
                "kind": "premise",
                "fields": {"position": idx},
            })
        # Edge from instance to conclusion
        ops.append({
            "op": "add_edge",
            "source": inst.id,
            "target": inst.conclusion,
            "kind": "derives",
            "fields": {},
        })

    # 3. Transform records
    for tr in plan.transforms:
        ops.append({
            "op": "upsert_node",
            "label": "TransformRecord",
            "id": f"tr-{tr.kind}-{tr.source}->{tr.target}",
            "fields": {
                "kind": tr.kind,
                "source": tr.source,
                "target": tr.target,
                "obligations": list(tr.obligations),
            },
        })

    return ops


def build_plan_proposal(
    plan: Plan,
    *,
    proof_id: str,
    actor: str = "tpps-worker",
    worker_class: str = "formal-prover",
    base_revision: int | None = None,
    lease_id: str | None = None,
    fencing_token: int | None = None,
) -> PlanProposal:
    """Build an inert proposal containing the plan's operations."""
    ops = plan_to_inert_ops(plan)
    return PlanProposal(
        proof_id=proof_id,
        actor=actor,
        worker_class=worker_class,
        ops=tuple(ops),
        base_revision=base_revision,
        lease_id=lease_id,
        fencing_token=fencing_token,
    )


def plan_to_gate_proposal(
    plan: Plan,
    *,
    proof_id: str,
    target_id: str,
    actor: str = "tpps-worker",
    worker_class: str = "coordinator",
    base_revision: int,
    lease_id: str,
    fencing_token: int,
) -> PlanProposal:
    """Propose typed claims and dependencies without asserting formal replay.

    Enforces `persistent-atp` `GATE_LABELS`, `EDGE_ENDPOINTS`, `<proof_id>/` scoping,
    valid `WorkerClass`, an explicit target, `base_revision`, and a live write-lease
    token pair. Obtain the lease for this proof and revision from the gate's store.
    It does not emit formal-run, formal-state, tactic, or executor-acceptance
    operations.
    """
    if (
        not isinstance(base_revision, int)
        or isinstance(base_revision, bool)
        or base_revision < 0
    ):
        raise ValueError("base_revision must be a non-negative integer")
    if not isinstance(proof_id, str) or not proof_id.strip():
        raise ValueError("proof_id must be non-empty")
    if not isinstance(lease_id, str) or not lease_id.strip():
        raise ValueError("lease_id must be non-empty")
    if type(fencing_token) is not int or fencing_token <= 0:
        raise ValueError("fencing_token must be a positive integer")
    if not isinstance(target_id, str) or not target_id:
        raise ValueError("target_id must be non-empty")
    if target_id not in plan.stmts:
        raise ValueError(f"target statement {target_id!r} is not in the plan")
    if plan.stmts[target_id].layer is not Layer.COMMITTED:
        raise ValueError("target_id must identify a committed claim")

    ops: list[dict[str, Any]] = []
    root_proof_id = f"{proof_id}/proof-root"
    ops.append({
        "op": "upsert_node",
        "label": "Proof",
        "id": root_proof_id,
        "fields": {"title": plan.id},
    })

    # Obligations remain in TPPS until a formal runner actually discharges them.
    obl_ids = {o for inst in plan.insts.values() for o in inst.obligations}
    if target_id in obl_ids:
        raise ValueError("target_id cannot identify an undischarged obligation")
    included_ids = set(plan.stmts) - obl_ids
    if "proof-root" in included_ids:
        raise ValueError("plan node id 'proof-root' conflicts with CommitGate root id")
    for nid, node in plan.stmts.items():
        if nid in obl_ids:
            continue
        scoped_id = f"{proof_id}/{nid}"
        statement = repr(node.stmt)
        if node.evidence.formal is Formal.KERNEL:
            env = node.evidence.env_hash.strip()
            if not env or env.startswith(("mock-", "forged-")):
                raise ValueError(
                    f"node {nid!r} claims Formal.KERNEL without a verified environment hash"
                )
        evidence_fields = {
            "evidence_formal": node.evidence.formal.name,
            "evidence_certified": node.evidence.certified.name,
            "evidence_reviewed": node.evidence.reviewed.name,
            "evidence_empirical": node.evidence.empirical.name,
            "evidence_fresh": node.evidence.fresh.name,
            "env_hash": node.evidence.env_hash,
        }
        provenance = {
            "source_span": node.provenance.source_span,
            "extraction_confidence": node.provenance.extraction_confidence,
            "producing_attempt": node.provenance.producing_attempt,
        }
        if node.layer is Layer.SPECULATIVE:
            ops.append({
                "op": "upsert_node",
                "label": "SpeculativeHypothesis",
                "id": scoped_id,
                "fields": {"statement": statement, **evidence_fields, **provenance},
            })
        else:
            ops.append({
                "op": "upsert_node",
                "label": "Claim",
                "id": scoped_id,
                "fields": {
                    "statement": statement,
                    "status": "provisional",
                    **evidence_fields,
                    **provenance,
                },
            })

    # A dependency edge records plan structure; it does not assert a proof step.
    for inst in plan.insts.values():
        concl_id = f"{proof_id}/{inst.conclusion}"
        for prem_id in inst.premises:
            if (prem_id in included_ids and inst.conclusion in included_ids
                    and plan.stmts[prem_id].layer is Layer.COMMITTED
                    and plan.stmts[inst.conclusion].layer is Layer.COMMITTED):
                ops.append({
                    "op": "add_edge",
                    "rel": "DEPENDS_ON",
                    "src": concl_id,
                    "dst": f"{proof_id}/{prem_id}",
                    "edge_id": f"{proof_id}/dep-{inst.id}-{prem_id}",
                    "fields": {},
                })

    ops.append({
        "op": "add_edge",
        "rel": "HAS_TARGET",
        "src": root_proof_id,
        "dst": f"{proof_id}/{target_id}",
        "edge_id": f"{proof_id}/has-target-{target_id}",
        "fields": {},
    })

    return PlanProposal(
        proof_id=proof_id,
        actor=actor,
        worker_class=worker_class,
        ops=tuple(ops),
        base_revision=base_revision,
        lease_id=lease_id,
        fencing_token=fencing_token,
    )


def submit_to_commit_gate(
    proposal: PlanProposal,
    gate: Any,
) -> Any:
    """Submit an inert proposal through the external commit gate.

    Never writes to a local journal directly. Raises CommitGateRejectionError
    if the gate rejects the proposal.
    """
    if not hasattr(gate, "commit"):
        raise TypeError(f"expected CommitGate object with .commit() method, got {type(gate)!r}")

    # Convert only for the real gate; lightweight test doubles keep the inert DTO.
    payload = proposal
    try:
        from commit_gate.gate import CommitGate
        from commit_gate.proposal import Proposal
        if isinstance(gate, CommitGate):
            payload = Proposal.from_dict(proposal.to_dict())
    except ImportError as exc:
        if type(gate).__module__.startswith("commit_gate."):
            raise RuntimeError(
                "persistent-atp CommitGate is present but its Proposal API "
                "could not be imported"
            ) from exc

    result = gate.commit(payload)

    # Check acceptance
    accepted = getattr(result, "accepted", False)
    if isinstance(result, Mapping):
        accepted = result.get("accepted", False)

    if not accepted:
        rejections = getattr(result, "rejections", ())
        if isinstance(result, Mapping):
            rejections = result.get("rejections", ())
        raise CommitGateRejectionError(
            f"CommitGate rejected proposal for proof {proposal.proof_id!r}: {rejections}",
            rejections=list(rejections),
        )

    return result


def open_pinned_journal_gate(
    database_path: str | Path,
    proof_id: str,
) -> tuple[Any, Any]:
    """Open the pinned persistent-atp journal and reconstruct its read view.

    The caller must supply a live lease separately. This helper never acquires
    or supersedes leases and never edits the sibling repository.
    """
    try:
        distribution = importlib.metadata.distribution("persistent-atp")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "CommitGate integration requires the optional dependency: "
            "`uv sync --extra commit-gate`"
        ) from exc
    direct_url_text = distribution.read_text("direct_url.json")
    if direct_url_text is None:
        raise RuntimeError(
            "persistent-atp must be installed from the pinned upstream/main commit"
        )
    direct_url = json.loads(direct_url_text)
    vcs_info = direct_url.get("vcs_info", {}) if isinstance(direct_url, dict) else {}
    installed_commit = vcs_info.get("commit_id") if isinstance(vcs_info, dict) else None
    if installed_commit != PERSISTENT_ATP_COMMIT:
        raise RuntimeError(
            "persistent-atp compatibility mismatch: expected "
            f"{PERSISTENT_ATP_COMMIT}, found {installed_commit!r}"
        )

    try:
        from commit_gate.gate import CommitGate
        from commit_gate.state import MemoryView
        from commit_gate.store import JournalStore
    except ImportError as exc:
        raise RuntimeError(
            "pinned persistent-atp distribution is missing its CommitGate API"
        ) from exc

    store = JournalStore(str(database_path))
    verified_revisions = store.verify_chain(proof_id)
    view = MemoryView()
    for revision in range(1, verified_revisions + 1):
        view.apply_journal_event(store, proof_id, revision)
    return CommitGate(view, store), store


def build_replayed_proof_proposal(
    plan: Plan,
    replay_artifact: LeanReplayArtifact,
    *,
    proof_id: str,
    target_id: str,
    base_revision: int,
    lease_id: str,
    fencing_token: int,
    actor: str,
    atp_actor: str,
    replay_actor: str,
    worker_class: str = "coordinator",
) -> PlanProposal:
    """Build a stable-branch CommitGate proposal for an independently replayed proof.

    The claim remains provisional: this proposal records the search/replay graph
    and evidence, but does not bypass alignment or promote the claim's status.
    """
    if type(replay_artifact) is not LeanReplayArtifact:
        raise TypeError("CommitGate submission requires a LeanReplayArtifact from the replay runner")
    _validate_gate_tokens(proof_id, base_revision, lease_id, fencing_token)
    if not all(
        isinstance(identity, str) and identity.strip()
        for identity in (actor, atp_actor, replay_actor, worker_class)
    ):
        raise ValueError("CommitGate actor identities and worker class are required")
    if len({actor, atp_actor, replay_actor}) != 3:
        raise ValueError("ATP, Lean replay, and gate actor identities must be distinct")
    if target_id not in plan.stmts:
        raise ValueError(f"target statement {target_id!r} is not in the plan")
    target = plan.stmts[target_id]
    attested_evidence = replay_artifact.to_evidence()
    if target.evidence != attested_evidence:
        raise ValueError(
            "target evidence does not match the compiler-attested Lean replay artifact"
        )
    goal = _verified_plan_goal(plan, target_id)
    _verify_replay(plan, replay_artifact, goal)
    candidate = _verified_candidate(plan, goal)
    source = plan.metadata.get("data_source")
    if not isinstance(source, Mapping):
        raise ValueError("typed plan has no source provenance")

    run_id = candidate["run_id"]
    trace = candidate["proof_trace"]
    environment_hash = replay_artifact.environment_sha256
    root_id = f"{proof_id}/formal-state-{run_id}-root"
    proof_root_id = f"{proof_id}/proof-root"
    claim_id = f"{proof_id}/claim-{_stable_id(target_id)}"
    declaration_id = f"{proof_id}/declaration-{run_id}"
    run_node_id = f"{proof_id}/formal-run-{run_id}"
    certificate_id = f"{proof_id}/certificate-{run_id}"
    replay_id = f"{proof_id}/lean-replay-{replay_artifact.source_sha256[7:23]}"
    environment_id = f"{proof_id}/environment-{environment_hash[7:23]}"

    operations: list[dict[str, Any]] = [
        _upsert("Proof", proof_root_id, {"title": plan.id}),
        _upsert("Claim", claim_id, {
            "statement": goal.proposition,
            "status": "provisional",
            "source_span": str(source.get("reference", "")),
            "producing_attempt": run_id,
            "snapshot_sha256": str(source.get("snapshot_sha256", "")),
        }),
        _upsert("FormalDeclaration", declaration_id, {
            "lean_name": replay_artifact.theorem_name,
            "lean_type": goal.proposition,
            "lean_value": replay_artifact.source_path.read_text(encoding="utf-8"),
            "module_path": str(replay_artifact.source_path),
            "status": "replay-accepted",
            "environment_hash": environment_hash,
            "goal_sha256": goal.sha256,
        }),
        _upsert("Environment", environment_id, {
            "environment_hash": environment_hash,
            "toolchain": replay_artifact.lean_version,
        }),
        _upsert("FormalRun", run_node_id, {
            "actor": atp_actor,
            "start_time": candidate["started_at"],
            "status": "proved-pending-replay",
            "run_id": run_id,
            "goal_sha256": goal.sha256,
            "search_artifact_sha256": candidate["search_artifact_sha256"],
            "environment_hash": environment_hash,
            "termination_reason": candidate.get("termination_reason"),
        }),
        _upsert("Certificate", certificate_id, {
            "actor": atp_actor,
            "producer_run_id": run_node_id,
            "artifact_hash": replay_artifact.source_sha256,
            "environment_hash": environment_hash,
            "status": "replay-accepted",
            "goal_sha256": goal.sha256,
            "trace_sha256": replay_artifact.trace_sha256,
        }),
        _upsert("LeanReplay", replay_id, {
            "actor": replay_actor,
            "certificate_id": certificate_id,
            "replayed_at": replay_artifact.replayed_at,
            "status": "verified",
            "sorry_detected": False,
            "artifact_hash": replay_artifact.source_sha256,
            "environment_hash": environment_hash,
            "goal_sha256": goal.sha256,
            "trace_sha256": replay_artifact.trace_sha256,
        }),
    ]

    def add_trace_node(
        node: Mapping[str, Any],
        path: tuple[int, ...],
        state_id: str,
    ) -> None:
        children = node.get("subgoals", [])
        tactic_id = f"{proof_id}/tactic-{run_id}-{'-'.join(map(str, path)) or 'root'}"
        goal_text = goal.proposition if not path else node["goal"]
        goal_hash = _sha256(goal_text.encode("utf-8"))
        operations.append(_upsert("FormalState", state_id, {
            "goal_text": goal_text,
            "exact_hash": goal_hash,
            "is_theorem": not path,
            "status": "lean-verified",
            "run_id": run_id,
        }))
        operations.append(_upsert("TacticApplication", tactic_id, {
            "tactic_label": node["tactic"],
            "tactic_arguments": list(node.get("arguments", [])),
            "subgoal_count": len(children),
            "executor_result": "lean-accepted",
            "status": "closed",
            "run_id": run_id,
            "trace_sha256": replay_artifact.trace_sha256,
        }))
        operations.append(_edge(
            "HAS_TACTIC", state_id, tactic_id,
            f"{proof_id}/has-tactic-{run_id}-{'-'.join(map(str, path)) or 'root'}",
        ))
        if not children:
            operations.append(_edge(
                "CLOSES_STATE", tactic_id, state_id,
                f"{proof_id}/closes-state-{run_id}-{'-'.join(map(str, path)) or 'root'}",
            ))
        for index, child in enumerate(children):
            child_path = (*path, index)
            child_state_id = (
                f"{proof_id}/formal-state-{run_id}-"
                + "-".join(map(str, child_path))
            )
            operations.append(_edge(
                "FORMAL_REQUIRES",
                tactic_id,
                child_state_id,
                f"{proof_id}/requires-{run_id}-{'-'.join(map(str, child_path))}",
                fields={"child_index": index},
            ))
            add_trace_node(child, child_path, child_state_id)

    add_trace_node(trace, (), root_id)
    operations.extend([
        _edge("HAS_TARGET", proof_root_id, claim_id, f"{proof_id}/has-target-{run_id}"),
        _edge("PROVED_BY", claim_id, certificate_id, f"{proof_id}/proved-by-{run_id}"),
        _edge("HAS_ROOT", run_node_id, root_id, f"{proof_id}/has-root-{run_id}"),
        _edge("RAN_UNDER", run_node_id, environment_id, f"{proof_id}/ran-under-{run_id}"),
        _edge("SEARCHES", run_node_id, declaration_id, f"{proof_id}/searches-{run_id}"),
        _edge("PRODUCED_CERTIFICATE", run_node_id, certificate_id,
              f"{proof_id}/produced-certificate-{run_id}"),
        _edge("CERTIFIES", certificate_id, declaration_id,
              f"{proof_id}/certifies-{run_id}"),
        _edge("CERTIFICATE_ENVIRONMENT", certificate_id, environment_id,
              f"{proof_id}/certificate-environment-{run_id}"),
        _edge("REPLAYED_BY", certificate_id, replay_id,
              f"{proof_id}/replayed-by-{run_id}"),
        _edge("REPLAY_ENVIRONMENT", replay_id, environment_id,
              f"{proof_id}/replay-environment-{run_id}"),
        _edge("PINNED_ENVIRONMENT", declaration_id, environment_id,
              f"{proof_id}/pinned-environment-{run_id}"),
    ])
    return PlanProposal(
        proof_id=proof_id,
        actor=actor,
        worker_class=worker_class,
        ops=tuple(operations),
        base_revision=base_revision,
        lease_id=lease_id,
        fencing_token=fencing_token,
    )


def record_replayed_proof_commit(
    plan: Plan,
    target_id: str,
    commit_result: Any,
) -> Plan:
    """Record accepted journal provenance and only then promote its plan layer."""
    accepted = getattr(commit_result, "accepted", None)
    revision = getattr(commit_result, "revision", None)
    event_hash = getattr(commit_result, "event_hash", None)
    if isinstance(commit_result, Mapping):
        accepted = commit_result.get("accepted", accepted)
        revision = commit_result.get("revision", revision)
        event_hash = commit_result.get("event_hash", event_hash)
    if accepted is not True:
        raise ValueError("cannot mark a plan committed after a rejected gate result")
    if not isinstance(revision, int) or not isinstance(event_hash, str) or not event_hash:
        raise ValueError("accepted CommitGate result is missing durable provenance")
    if target_id not in plan.stmts:
        raise ValueError(f"target statement {target_id!r} is not in the plan")
    apply_commit_provenance(plan, commit_result)
    plan.stmts[target_id].layer = Layer.COMMITTED
    plan.metadata["commit_gate"] = {
        "status": "accepted",
        "revision": revision,
        "event_hash": event_hash,
        "target_id": target_id,
    }
    return plan


def apply_commit_provenance(plan: Plan, commit_result: Any) -> Plan:
    """Update plan provenance with the durable revision and event hash."""
    rev = getattr(commit_result, "revision", None)
    event_hash = getattr(commit_result, "event_hash", "")
    if isinstance(commit_result, Mapping):
        rev = commit_result.get("revision", rev)
        event_hash = commit_result.get("event_hash", event_hash)

    prov_str = f"persistent-atp:rev-{rev}:{event_hash}"
    for node in plan.stmts.values():
        node.provenance = Provenance(
            producing_attempt="; ".join(filter(
                None, (node.provenance.producing_attempt, prov_str)
            )),
            source_span=node.provenance.source_span,
            extraction_confidence=node.provenance.extraction_confidence,
            kernel_artifact=node.provenance.kernel_artifact,
        )
    for inst in plan.insts.values():
        inst.provenance = Provenance(
            producing_attempt="; ".join(filter(
                None, (inst.provenance.producing_attempt, prov_str)
            )),
            source_span=inst.provenance.source_span,
            extraction_confidence=inst.provenance.extraction_confidence,
            kernel_artifact=inst.provenance.kernel_artifact,
        )
    return plan


def _validate_gate_tokens(
    proof_id: str,
    base_revision: int,
    lease_id: str,
    fencing_token: int,
) -> None:
    if not isinstance(proof_id, str) or not proof_id.strip() or "/" in proof_id:
        raise ValueError("proof_id must be a non-empty, unscoped identifier")
    if type(base_revision) is not int or base_revision < 0:
        raise ValueError("base_revision must be a non-negative integer")
    if not isinstance(lease_id, str) or not lease_id.strip():
        raise ValueError("lease_id must be non-empty")
    if type(fencing_token) is not int or fencing_token <= 0:
        raise ValueError("fencing_token must be a positive integer")


def _verified_plan_goal(plan: Plan, target_id: str) -> LeanGoal:
    raw = plan.metadata.get("lean_goal")
    if not isinstance(raw, Mapping):
        raise ValueError("typed plan is missing exact Lean goal provenance")
    if raw.get("target_id") != target_id:
        raise ValueError("Lean goal is bound to a different plan target")
    proposition = raw.get("proposition")
    hypotheses = raw.get("hypotheses")
    if not isinstance(proposition, str) or not isinstance(hypotheses, list):
        raise ValueError("typed plan contains malformed Lean goal provenance")
    goal = LeanGoal(proposition, tuple(hypotheses))
    if raw.get("sha256") != goal.sha256:
        raise ValueError("typed plan Lean goal digest is invalid")
    return goal


def _verified_candidate(plan: Plan, goal: LeanGoal) -> dict[str, Any]:
    candidate = plan.metadata.get("atp_candidate")
    if not isinstance(candidate, Mapping) or candidate.get("solved") is not True:
        raise ValueError("typed plan has no solved ATP candidate")
    if candidate.get("goal_sha256") != goal.sha256:
        raise ValueError("ATP candidate is bound to a different Lean goal")
    proof_trace = candidate.get("proof_trace")
    if not isinstance(proof_trace, Mapping) or proof_trace.get("goal") != goal.proposition:
        raise ValueError("ATP proof trace root does not match the typed Lean goal")
    artifact_path = candidate.get("search_artifact_path")
    artifact_hash = candidate.get("search_artifact_sha256")
    if not isinstance(artifact_path, str) or not isinstance(artifact_hash, str):
        raise ValueError("ATP candidate artifact provenance is incomplete")
    artifact_file = Path(artifact_path)
    if not artifact_file.is_file():
        raise FileNotFoundError(f"ATP candidate artifact is missing: {artifact_file}")
    raw = artifact_file.read_bytes()
    if "sha256:" + hashlib.sha256(raw).hexdigest() != artifact_hash:
        raise ValueError("ATP candidate artifact digest does not match its saved file")
    record = json.loads(raw)
    result = record.get("result") if isinstance(record, dict) else None
    if (
        not isinstance(record, dict)
        or record.get("goal_sha256") != goal.sha256
        or record.get("goal") != {
            "proposition": goal.proposition,
            "hypotheses": list(goal.hypotheses),
        }
        or not isinstance(result, dict)
        or result.get("proof_trace") != proof_trace
        or record.get("run_id") != candidate.get("run_id")
    ):
        raise ValueError("ATP candidate artifact does not match the typed-plan record")
    if not isinstance(candidate.get("run_id"), str) or not candidate["run_id"]:
        raise ValueError("ATP candidate run identity is missing")
    started_at = record.get("started_at")
    if not isinstance(started_at, str) or not started_at:
        raise ValueError("ATP candidate start time is missing from its artifact")
    return {
        "run_id": candidate["run_id"],
        "proof_trace": proof_trace,
        "search_artifact_sha256": artifact_hash,
        "started_at": started_at,
        "termination_reason": result.get("termination_reason"),
    }


def _verify_replay(
    plan: Plan,
    artifact: LeanReplayArtifact,
    goal: LeanGoal,
) -> None:
    replay = plan.metadata.get("replay_artifact")
    if not isinstance(replay, Mapping):
        raise ValueError("typed plan has no successful Lean replay provenance")
    if artifact.goal_sha256 != goal.sha256 or replay.get("goal_sha256") != goal.sha256:
        raise ValueError("Lean replay is not bound to the exact typed-plan goal")
    if artifact.sorry_detected:
        raise ValueError("Lean replay artifact contains sorryAx")
    artifact_path = artifact.source_path
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Lean replay source is missing: {artifact_path}")
    source_hash = "sha256:" + hashlib.sha256(artifact_path.read_bytes()).hexdigest()
    if source_hash != artifact.source_sha256 or replay.get("source_sha256") != source_hash:
        raise ValueError("Lean replay source artifact digest mismatch")
    candidate = plan.metadata.get("atp_candidate")
    trace = candidate.get("proof_trace") if isinstance(candidate, Mapping) else None
    if not isinstance(trace, Mapping):
        raise ValueError("typed plan has no structured ATP trace")
    expected_source = render_replay_source(
        goal, trace, artifact.theorem_name
    ).encode("utf-8")
    if artifact_path.read_bytes() != expected_source:
        raise ValueError("Lean source artifact is not the exact replay of this goal and trace")
    if replay.get("trace_sha256") != artifact.trace_sha256:
        raise ValueError("Lean replay trace digest does not match the typed plan")
    if replay.get("environment_sha256") != artifact.environment_sha256:
        raise ValueError("Lean replay environment digest does not match the typed plan")
    if replay.get("sorry_detected") is not False:
        raise ValueError("typed plan does not record sorry-free Lean replay")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", artifact.environment_sha256):
        raise ValueError("Lean replay environment digest is malformed")


def _upsert(label: str, node_id: str, fields: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "op": "upsert_node",
        "label": label,
        "id": node_id,
        "fields": dict(fields),
    }


def _edge(
    relation: str,
    source: str,
    target: str,
    edge_id: str,
    *,
    fields: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "op": "add_edge",
        "rel": relation,
        "src": source,
        "dst": target,
        "edge_id": edge_id,
        "fields": dict(fields or {}),
    }


def _stable_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _sha256(value: bytes) -> str:
    return "sha256:" + hashlib.sha256(value).hexdigest()


def project_journal_to_mork(store: Any, proof_id: str) -> list[str]:
    """Project every committed event for ``proof_id`` into MORK atom commands."""
    try:
        from mork.projector.core import project_event_journal
    except ImportError as exc:
        raise RuntimeError(
            "mork.projector.core is unavailable; install persistent-atp"
        ) from exc

    chain = list(store.read_chain(proof_id))
    payloads = list(store.read_events(proof_id))
    if len(chain) != len(payloads):
        raise ValueError(
            f"journal chain/event length mismatch for {proof_id!r}: "
            f"{len(chain)} != {len(payloads)}"
        )
    events = [
        {
            "revision": rev,
            "event_hash": event_hash,
            "payload": payload,
        }
        for (rev, event_hash, _prev_hash), payload in zip(chain, payloads)
    ]
    return list(project_event_journal({"events": events}))


def export_plan_to_commit_gate_and_mork(
    plan: Plan,
    *,
    database_path: str | Path,
    proof_id: str,
    target_id: str,
    actor: str = "tpps-worker",
    worker_class: str = "coordinator",
    lease_id: str = "lease-1",
    base_revision: int | None = None,
    fencing_token: int | None = None,
) -> dict[str, Any]:
    """Submit a typed proof plan through CommitGate and project its journal to MORK."""
    gate, store = open_pinned_journal_gate(database_path, proof_id)
    try:
        if base_revision is None:
            head_rev = store.head(proof_id)
            base_revision = head_rev[0] if isinstance(head_rev, tuple) else int(head_rev or 0)
        if fencing_token is None:
            fencing_token = int(
                store.acquire_lease(
                    proof_id,
                    lease_id,
                    actor=actor,
                    worker_class=worker_class,
                )
            )
        proposal = plan_to_gate_proposal(
            plan,
            proof_id=proof_id,
            target_id=target_id,
            actor=actor,
            worker_class=worker_class,
            base_revision=base_revision,
            lease_id=lease_id,
            fencing_token=fencing_token,
        )
        result = submit_to_commit_gate(proposal, gate)
        accepted = getattr(result, "accepted", None)
        revision = getattr(result, "revision", None)
        event_hash = getattr(result, "event_hash", None)
        if isinstance(result, Mapping):
            accepted = result.get("accepted", accepted)
            revision = result.get("revision", revision)
            event_hash = result.get("event_hash", event_hash)
        if accepted is not True:
            raise ValueError(f"CommitGate rejected proposal for {proof_id!r}: {result!r}")
        apply_commit_provenance(plan, result)
        mork_commands = project_journal_to_mork(store, proof_id)
        return {
            "accepted": True,
            "proof_id": proof_id,
            "revision": revision,
            "event_hash": event_hash,
            "mork_commands": mork_commands,
            "proposal": proposal,
        }
    finally:
        store.close()
