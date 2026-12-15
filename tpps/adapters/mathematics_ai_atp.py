"""Adapter connecting Typed Proof Plans to Mathematics-ai-atp and FormalATP backends.

Translates TPPS goal sequents and contexts into formal ATP requests, and converts
search graph outputs (states, tactic hyperedges, AND/OR alternatives, checkpoints,
and obstructions) into speculative TPPS plan nodes.

Soundness invariant: Every converted result remains strictly in Layer.SPECULATIVE
with empty formal evidence until accepted by replay and promotion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Mapping
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from tpps.core.certificates import CertificateRecord, CertificateStatus
from tpps.core.evidence import Empirical, Evidence
from tpps.core.plan import Layer, MethodInstance, Plan, Provenance, StmtNode
from tpps.core.stmt import Shape, Stmt
from tpps.reasoning.backward_chain import TypedResidual, classify_residual


REQUEST_REQUIRED_FIELDS = (
    "proof_id",
    "claim_id",
    "formal_declaration_id",
    "run_id",
    "base_revision",
    "lease_id",
    "fencing_token",
    "lean_source_artifact",
    "environment_id",
    "environment_hash",
)


@dataclass(frozen=True)
class LeanGoal:
    """An exact Lean proposition and its local hypotheses.

    A typed TPPS ``Stmt`` is not itself a Lean expression; callers must supply
    an explicit erasure rather than silently dropping shape arguments.
    """

    proposition: str
    hypotheses: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.proposition, str) or not self.proposition.strip():
            raise ValueError("Lean proposition must be a non-empty string")
        if not isinstance(self.hypotheses, tuple):
            raise TypeError("Lean hypotheses must be a tuple of local-context strings")
        if any(not isinstance(item, str) or not item.strip() for item in self.hypotheses):
            raise ValueError("Lean hypotheses must be non-empty strings")

    @property
    def sha256(self) -> str:
        encoded = json.dumps(
            {"proposition": self.proposition, "hypotheses": self.hypotheses},
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        import hashlib

        return "sha256:" + hashlib.sha256(encoded).hexdigest()


def build_search_request(
    *,
    proof_id: str,
    claim_id: str,
    formal_declaration_id: str,
    run_id: str,
    base_revision: int,
    lease_id: str,
    fencing_token: int,
    lean_source_artifact: str,
    environment_id: str,
    environment_hash: str,
    goal: LeanGoal,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a validated request mapping to FormalATP / Mathematics-ai-atp.

    Keeps integration provenance beside the exact Lean goal. TPPS statements
    must first pass through an explicit erasure into ``LeanGoal``.
    """
    if not isinstance(goal, LeanGoal):
        raise TypeError(
            "goal must be an exact LeanGoal; typed TPPS statements need explicit erasure"
        )

    req: dict[str, Any] = {
        "proof_id": proof_id,
        "claim_id": claim_id,
        "formal_declaration_id": formal_declaration_id,
        "run_id": run_id,
        "base_revision": base_revision,
        "lease_id": lease_id,
        "fencing_token": fencing_token,
        "lean_source_artifact": lean_source_artifact,
        "environment_id": environment_id,
        "environment_hash": environment_hash,
        "goal_text": goal.proposition,
        "context": list(goal.hypotheses),
    }
    if budget is not None:
        req["budget"] = dict(budget)

    # Validate all required fields are present and non-empty
    missing = [f for f in REQUEST_REQUIRED_FIELDS if req.get(f) is None]
    if missing:
        raise ValueError(f"missing required search request fields: {missing}")

    return req


def build_prove_payload(
    goal: LeanGoal,
    *,
    backend: str = "accepted-gnn",
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the payload accepted by Mathematics-ai-atp's ``POST /prove``."""
    if not isinstance(goal, LeanGoal):
        raise TypeError("goal must be an exact LeanGoal")
    if not isinstance(backend, str) or not backend.strip():
        raise ValueError("ATP backend must be a non-empty string")

    payload: dict[str, Any] = {
        "backend": backend.strip(),
        "goal": goal.proposition,
        "hypotheses": list(goal.hypotheses),
    }
    if budget is not None:
        supported_budget_fields = {"max_depth", "max_nodes", "timeout"}
        unsupported = sorted(set(budget) - supported_budget_fields)
        if unsupported:
            raise ValueError(f"unsupported /prove budget fields: {unsupported}")
        if any(value is None for value in budget.values()):
            raise ValueError("ATP budget values must not be None")
        payload.update(budget)
    return payload


def search_with_mathematics_ai_atp(
    base_url: str,
    goal: LeanGoal,
    *,
    budget: dict[str, Any] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Request a proof-search result from Mathematics-ai-atp's `/prove` API.

    The response is untrusted search output. A solved response is still only a
    candidate until its trace is replayed independently with Lean.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        raise ValueError("ATP base_url must be a non-empty URL")
    if timeout <= 0:
        raise ValueError("ATP request timeout must be positive")

    url = f"{base_url.rstrip('/')}/prove"
    body = json.dumps(
        build_prove_payload(goal, budget=budget),
        separators=(",", ":"),
    ).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            response_body = response.read()
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Mathematics-ai-atp returned HTTP {exc.code}: {detail}"
        ) from exc
    except URLError as exc:
        raise RuntimeError(
            f"could not reach Mathematics-ai-atp at {url}: {exc.reason}"
        ) from exc

    try:
        result = json.loads(response_body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Mathematics-ai-atp returned invalid JSON") from exc
    if not isinstance(result, dict):
        raise ValueError("Mathematics-ai-atp response must be a JSON object")
    if not isinstance(result.get("solved"), bool):
        raise ValueError("Mathematics-ai-atp response is missing boolean 'solved'")
    if result["solved"] and not isinstance(result.get("proof_trace"), dict):
        raise ValueError(
            "Mathematics-ai-atp reported solved without a structured proof_trace"
        )
    return result


@dataclass
class ConvertedSearchResult:
    """Output of converting a formal ATP search graph into a TPPS plan representation."""

    plan: Plan
    disposition: str
    run_id: str
    environment_hash: str
    root_state_id: str = ""
    candidate_certificate: CertificateRecord | None = None
    obstructions: list[dict[str, Any]] = field(default_factory=list)
    budget_used: dict[str, Any] = field(default_factory=dict)
    residuals: list[TypedResidual] = field(default_factory=list)
    sharper_subgoals: list[str] = field(default_factory=list)
    quarantined_pln: list[dict[str, Any]] = field(default_factory=list)

    @property
    def is_proved_pending_replay(self) -> bool:
        return self.disposition == "proved-pending-replay"

    @property
    def is_counterexample(self) -> bool:
        return self.disposition == "counterexample"


def convert_search_result(
    result: Mapping[str, Any],
    plan_id: str = "",
) -> ConvertedSearchResult:
    """Convert an external formal search result into a speculative TPPS plan graph.

    All nodes and method instances are marked as Layer.SPECULATIVE.
    Positive formal evidence is never assigned directly here.
    """
    pid = plan_id or result.get("proof_id", "search-plan")
    plan = Plan(pid)

    disposition = result.get("disposition", "unknown")
    run_id = result.get("run_id", "")
    env_hash = result.get("environment_hash", "")
    root_state_id = result.get("root_state_id", "")

    prov = Provenance(
        producing_attempt=f"formal_atp:{run_id}",
        source_span=result.get("declaration_id", ""),
        extraction_confidence=1.0 if disposition == "proved-pending-replay" else 0.0,
    )

    quarantined_pln: list[dict[str, Any]] = []
    if isinstance(result.get("pln_annotations"), list):
        quarantined_pln.extend(
            dict(item) for item in result["pln_annotations"] if isinstance(item, Mapping)
        )

    # 1. Convert formal states into statement nodes
    states = result.get("states", [])
    state_texts: dict[str, str] = {}
    for st in states:
        sid = st.get("state_id", "")
        text = st.get("goal_text", sid)
        state_texts[sid] = text
        if isinstance(st.get("pln_fallback"), Mapping):
            quarantined_pln.append({"state_id": sid, **dict(st["pln_fallback"])})
        shape = Shape(text, sort="Prop")
        counter_ev = Evidence()
        if disposition == "counterexample" and sid == root_state_id:
            counter_ev = Evidence(empirical=Empirical.SAMPLED, env_hash=env_hash)

        node = StmtNode(
            id=sid,
            stmt=Stmt(shape=shape),
            layer=Layer.SPECULATIVE,
            evidence=Evidence(),  # Strictly speculative; no positive evidence invented
            counter_evidence=counter_ev,
            provenance=prov,
        )
        plan.add_stmt(node)

    # 2. Convert tactic hyperedges into speculative method instances
    tactic_edges = result.get("tactic_edges", [])
    expanded_sources: set[str] = set()
    for edge in tactic_edges:
        tid = edge.get("tactic_id", "")
        source_id = edge.get("source_state_id", "")
        expanded_sources.add(source_id)
        produced_ids = edge.get("produced_goal_ids", [])
        tactic_label = edge.get("tactic_label", "tactic")
        executor_result = edge.get("executor_result", "")
        if isinstance(edge.get("pln_fallback"), Mapping):
            quarantined_pln.append({"tactic_id": tid, **dict(edge["pln_fallback"])})

        # In backward representation: conclusion is source goal, premises are subgoals
        inst = MethodInstance(
            id=tid,
            schema_ref=tactic_label,
            premises=list(produced_ids),
            conclusion=source_id,
            layer=Layer.SPECULATIVE,
            provenance=Provenance(
                producing_attempt=f"tactic:{tid}:{executor_result}",
                extraction_confidence=1.0 if executor_result == "lean-accepted" else 0.0,
            ),
        )
        plan.add_inst(inst)

    # 3. Candidate certificate (candidate status only)
    candidate_cert: CertificateRecord | None = None
    cert_data = result.get("certificate")
    if cert_data is not None and isinstance(cert_data, Mapping):
        candidate_cert = CertificateRecord(
            certificate_id=cert_data.get("artifact_hash", f"cert-{run_id}"),
            procedure="formal-search",
            verifier_id="lean4-kernel",
            artifact_ref=cert_data.get("artifact_hash", ""),
            env_hash=env_hash,
            status=CertificateStatus.CANDIDATE,
        )

    obstructions = [dict(o) for o in result.get("obstructions", []) if isinstance(o, Mapping)]
    residuals: list[TypedResidual] = []
    sharper_subgoals: list[str] = []

    def _add_residual(goal_text: str, origin: str, context: str) -> None:
        base = TypedResidual(
            shape=Shape(goal_text, sort="Prop"),
            origin_schema=origin,
            context=context,
        )
        classified = TypedResidual(
            shape=base.shape,
            origin_schema=base.origin_schema,
            context=base.context,
            critic_class=classify_residual(base, context),
        )
        residuals.append(classified)
        if goal_text and goal_text not in sharper_subgoals:
            sharper_subgoals.append(goal_text)

    for obs in obstructions:
        sid = str(obs.get("state_id", ""))
        goal_text = str(
            obs.get("subgoal")
            or obs.get("goal_text")
            or state_texts.get(sid, "")
            or sid
            or result.get("goal", "")
            or pid
        )
        origin = str(obs.get("reason") or obs.get("origin_schema") or disposition)
        ctx = str(obs.get("detail") or obs.get("context") or "")
        _add_residual(goal_text, origin, ctx)

    failed_disposition = disposition in {
        "exhausted",
        "budget-exhausted",
        "stagnated",
        "counterexample",
        "failed",
        "open",
        "incomplete",
    } or result.get("solved") is False
    if not residuals and failed_disposition:
        origin = (
            "budget-exhausted"
            if "budget" in disposition or "exhausted" in disposition
            else disposition
        )
        open_leaves = [
            st for st in states
            if st.get("state_id", "") and st.get("state_id", "") not in expanded_sources
        ]
        if open_leaves:
            for leaf in open_leaves:
                sid = str(leaf.get("state_id", ""))
                goal_text = str(leaf.get("goal_text") or sid)
                _add_residual(goal_text, origin, f"open leaf under {disposition}")
        else:
            fallback_goal = str(
                state_texts.get(root_state_id, "")
                or result.get("goal", "")
                or root_state_id
                or pid
            )
            _add_residual(fallback_goal, origin, f"search ended with {disposition}")

    if quarantined_pln:
        plan.metadata["quarantined_pln"] = quarantined_pln
    if residuals:
        plan.metadata["residuals"] = [
            {
                "goal": r.shape.head,
                "origin_schema": r.origin_schema,
                "critic_class": r.critic_class,
                "context": r.context,
            }
            for r in residuals
        ]
    if sharper_subgoals:
        plan.metadata["sharper_subgoals"] = list(sharper_subgoals)

    return ConvertedSearchResult(
        plan=plan,
        disposition=disposition,
        run_id=run_id,
        environment_hash=env_hash,
        root_state_id=root_state_id,
        candidate_certificate=candidate_cert,
        obstructions=obstructions,
        budget_used=dict(result.get("budget_used", {})),
        residuals=residuals,
        sharper_subgoals=sharper_subgoals,
        quarantined_pln=quarantined_pln,
    )

