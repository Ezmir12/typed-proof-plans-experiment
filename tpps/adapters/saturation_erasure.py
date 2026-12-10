"""Build and erase a bounded taint-saturation instance from a versioned fact snapshot."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from tpps.adapters.mathematics_ai_atp import LeanGoal
from tpps.adapters.lean_replay import LeanReplayArtifact, render_replay_source
from tpps.core.evidence import Formal
from tpps.core.plan import Layer, MethodInstance, Plan, Provenance, Role, StmtNode
from tpps.core.stmt import Const, Shape, Stmt
from tpps.core.typecheck import check_plan
from tpps.domains.rewriting import plan_a_rules as taint_saturation_rules, schema_library


_PREDICATE_IDS = {"ClaimStatus": 0, "DependsOn": 1, "Tainted": 2}


@dataclass(frozen=True)
class SaturationSnapshot:
    source_system: str
    source_revision: str
    source_ref: str
    snapshot_sha256: str
    active_domain: tuple[str, ...]
    initial_state: tuple[Shape, ...]


@dataclass(frozen=True)
class SaturationErasure:
    goal: LeanGoal
    encoded_states: tuple[tuple[tuple[int, int, int, int], ...], ...]
    target_id: str
    source_ref: str
    snapshot_sha256: str


def record_atp_candidate(
    plan: Plan,
    erasure: SaturationErasure,
    *,
    run_id: str,
    search_result: Mapping[str, Any],
    search_artifact_path: str,
    search_artifact_sha256: str,
) -> None:
    """Persist an ATP response as untrusted, speculative plan metadata."""
    if erasure.target_id not in plan.stmts:
        raise ValueError(f"erased target {erasure.target_id!r} is absent from plan")
    if search_result.get("solved") is True and not isinstance(
        search_result.get("proof_trace"), dict
    ):
        raise ValueError("solved ATP response has no structured proof_trace")
    plan.metadata["atp_candidate"] = {
        "run_id": run_id,
        "target_id": erasure.target_id,
        "goal_sha256": erasure.goal.sha256,
        "search_artifact_path": search_artifact_path,
        "search_artifact_sha256": search_artifact_sha256,
        "solved": search_result.get("solved") is True,
        "termination_reason": search_result.get("termination_reason"),
        "proof_trace": search_result.get("proof_trace"),
        "trust": "speculative-until-lean-replay",
    }


def load_saturation_snapshot(path: str | Path) -> SaturationSnapshot:
    """Load a portable, auditable saturation input snapshot.

    Expected JSON fields are `source.system`, `source.revision`,
    `source.reference`, `active_domain`, and ground `initial_state` facts.
    """
    snapshot_path = Path(path)
    raw = snapshot_path.read_bytes()
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid saturation snapshot JSON at {snapshot_path}") from exc
    if not isinstance(payload, dict):
        raise ValueError("saturation snapshot must be a JSON object")

    source = payload.get("source")
    if not isinstance(source, dict):
        raise ValueError("saturation snapshot requires a source object")
    source_system = _required_string(source, "system")
    source_revision = _required_string(source, "revision")
    source_ref = _required_string(source, "reference")

    active_domain_raw = payload.get("active_domain")
    if (
        not isinstance(active_domain_raw, list)
        or not all(isinstance(item, str) and item for item in active_domain_raw)
    ):
        raise ValueError("active_domain must be a list of non-empty strings")
    if len(set(active_domain_raw)) != len(active_domain_raw):
        raise ValueError("active_domain entries must be unique")

    initial_raw = payload.get("initial_state")
    if not isinstance(initial_raw, list):
        raise ValueError("initial_state must be a list")
    initial_state = tuple(_decode_ground_fact(item) for item in initial_raw)
    snapshot_hash = "sha256:" + hashlib.sha256(raw).hexdigest()
    return SaturationSnapshot(
        source_system=source_system,
        source_revision=source_revision,
        source_ref=source_ref,
        snapshot_sha256=snapshot_hash,
        active_domain=tuple(active_domain_raw),
        initial_state=initial_state,
    )


def build_saturation_plan(snapshot: SaturationSnapshot, *, plan_id: str) -> Plan:
    """Create an explicitly speculative typed plan from the supplied snapshot."""
    if not isinstance(snapshot, SaturationSnapshot):
        raise TypeError("snapshot must be a validated SaturationSnapshot")
    if not isinstance(plan_id, str) or not plan_id.strip():
        raise ValueError("plan_id must be non-empty")
    if not snapshot.active_domain:
        raise ValueError("saturation snapshot active_domain must not be empty")

    active = tuple(Const(value) for value in snapshot.active_domain)
    if len(set(snapshot.active_domain)) != len(snapshot.active_domain):
        raise ValueError("active-domain values must be unique")

    plan = Plan(plan_id)
    target_id = "termination-target"
    target = Shape(
        "Terminates",
        (Const("R_A"),),
        regime="finite-active",
        sort="RelSpace",
    )
    plan.add_stmt(StmtNode(
        target_id,
        Stmt(shape=target),
        layer=Layer.SPECULATIVE,
        provenance=Provenance(
            source_span=snapshot.source_ref,
            producing_attempt="saturation snapshot instantiation",
        ),
    ))
    plan.add_inst(MethodInstance(
        id="saturation-fads",
        schema_ref="FiniteActiveDomainSaturation",
        premises=[],
        conclusion=target_id,
        layer=Layer.SPECULATIVE,
        provenance=Provenance(
            source_span="rewriting:FiniteActiveDomainSaturation",
            producing_attempt="saturation instance construction",
        ),
    ))
    plan.add_stmt(StmtNode(
        "saturation-target",
        Stmt(shape=Shape(
            "RunReachesSaturation",
            (Const("R_A"), Const(snapshot.source_ref),
             Const(snapshot.snapshot_sha256)),
            sort="Prop",
        )),
        layer=Layer.SPECULATIVE,
        provenance=Provenance(
            source_span=snapshot.source_ref,
            producing_attempt="concrete saturation execution target",
        ),
    ))
    plan.roles.append(Role("saturation-target", "ConcreteInstance"))
    for index, fact in enumerate(snapshot.initial_state):
        node_id = f"initial-fact-{index}"
        plan.add_stmt(StmtNode(
            node_id,
            Stmt(shape=fact),
            layer=Layer.SPECULATIVE,
            provenance=Provenance(
                source_span=f"{snapshot.source_ref}#fact-{index}",
                producing_attempt="snapshot import",
            ),
        ))
        plan.roles.append(Role(node_id, "InitialFact"))

    plan.metadata.update({
        "mm2_rules": taint_saturation_rules(),
        "active_domain": active,
        "initial_state": snapshot.initial_state,
        "data_source": {
            "system": snapshot.source_system,
            "revision": snapshot.source_revision,
            "reference": snapshot.source_ref,
            "snapshot_sha256": snapshot.snapshot_sha256,
        },
        "general_termination_claim": {
            "target_id": target_id,
            "status": "unproved",
        },
    })
    report = check_plan(plan, schema_library())
    if not report.ok:
        raise ValueError(
            "saturation snapshot does not satisfy its typed conditions: "
            f"{report.diagnostic}"
        )
    return plan


def erase_saturation_plan(plan: Plan) -> SaturationErasure:
    """Erase the supported taint-saturation sublanguage into an exact Lean proposition.

    Only taint-propagation rules with ground `ClaimStatus`, `DependsOn`, and
    `Tainted` facts are supported. Other rule sets or fact shapes fail explicitly.
    """
    if plan.metadata.get("mm2_rules") != taint_saturation_rules():
        raise ValueError(
            "Lean erasure currently supports only the taint-propagation saturation rules"
        )
    source = plan.metadata.get("data_source")
    if not isinstance(source, Mapping):
        raise ValueError("saturation erasure requires versioned snapshot provenance")
    source_ref = source.get("reference")
    snapshot_hash = source.get("snapshot_sha256")
    if not isinstance(source_ref, str) or not source_ref:
        raise ValueError("saturation snapshot provenance is missing its source reference")
    if (
        not isinstance(snapshot_hash, str)
        or not snapshot_hash.startswith("sha256:")
        or len(snapshot_hash) != 71
        or any(char not in "0123456789abcdef" for char in snapshot_hash[7:])
    ):
        raise ValueError("saturation snapshot provenance is missing its content digest")
    target = plan.stmts.get("saturation-target")
    if target is None or target.stmt.shape != Shape(
        "RunReachesSaturation",
        (Const("R_A"), Const(source_ref), Const(snapshot_hash)),
        sort="Prop",
    ):
        raise ValueError("concrete saturation target does not match its provenance")

    report = check_plan(plan, schema_library())
    if not report.ok:
        raise ValueError(f"cannot erase an invalid saturation plan: {report.diagnostic}")
    initial_state = plan.metadata.get("initial_state")
    active_domain = plan.metadata.get("active_domain")
    if not isinstance(initial_state, (tuple, list)):
        raise ValueError("saturation initial_state must be an explicit sequence")
    if not initial_state:
        raise ValueError("saturation snapshot must contain initial facts")
    if not isinstance(active_domain, (tuple, list)):
        raise ValueError("saturation active_domain must be an explicit sequence")

    declared_domain = {
        item.value for item in active_domain if isinstance(item, Const)
    }
    if len(declared_domain) != len(active_domain):
        raise ValueError("saturation active_domain must contain only distinct constants")
    required_domain: set[str] = set()
    for fact in initial_state:
        _validate_saturation_fact(fact)
        required_domain.update(_constant_arguments(fact))
    fact_nodes = tuple(
        node.stmt.shape
        for node_id, node in plan.stmts.items()
        if node_id.startswith("initial-fact-")
    )
    if set(fact_nodes) != set(initial_state):
        raise ValueError("saturation initial facts do not match the typed plan nodes")
    for rule in taint_saturation_rules():
        for item in (*rule.antecedents_ext, *rule.consequents):
            required_domain.update(_constant_arguments(item))
    missing_domain = sorted(required_domain - declared_domain)
    if missing_domain:
        raise ValueError(
            "saturation active_domain omits constants used by the initial state "
            f"or rules: {missing_domain}"
        )
    identifiers = {
        value: index for index, value in enumerate(sorted(declared_domain))
    }
    domain_ids = sorted(identifiers.values())

    states = _saturate_taint_rules(
        tuple(initial_state),
        identifiers,
    )
    encoded_states = tuple(
        tuple(sorted(_encode_fact(fact, identifiers) for fact in state))
        for state in states
    )
    goal_text = _render_saturation_goal(
        domain_ids,
        identifiers["refuted"],
        encoded_states,
    )
    return SaturationErasure(
        goal=LeanGoal(goal_text),
        encoded_states=encoded_states,
        target_id="saturation-target",
        source_ref=source_ref,
        snapshot_sha256=snapshot_hash,
    )


def attach_replay_evidence(
    plan: Plan,
    erasure: SaturationErasure,
    replay_artifact: LeanReplayArtifact,
) -> None:
    """Bind successful Lean replay only to the exact concrete-run target."""
    if type(replay_artifact) is not LeanReplayArtifact:
        raise TypeError("replay evidence requires a LeanReplayArtifact from the replay runner")
    node = plan.stmts.get(erasure.target_id)
    if node is None:
        raise ValueError(f"erased target {erasure.target_id!r} is absent from plan")
    if replay_artifact.goal_sha256 != erasure.goal.sha256:
        raise ValueError("Lean replay goal digest does not match the saturation erasure")
    source = plan.metadata.get("data_source")
    if not isinstance(source, Mapping):
        raise ValueError("saturation data-source provenance is missing")
    if source.get("reference") != erasure.source_ref:
        raise ValueError("Lean replay provenance points at a different snapshot")
    if source.get("snapshot_sha256") != erasure.snapshot_sha256:
        raise ValueError("Lean replay snapshot digest does not match the typed plan")
    candidate = plan.metadata.get("atp_candidate")
    if not isinstance(candidate, Mapping):
        raise ValueError("saturation ATP candidate provenance is missing")
    if candidate.get("solved") is not True:
        raise ValueError("cannot attach replay evidence to an unsolved ATP result")
    if candidate.get("goal_sha256") != erasure.goal.sha256:
        raise ValueError("ATP candidate goal digest does not match the saturation erasure")
    proof_trace = candidate.get("proof_trace")
    if not isinstance(proof_trace, Mapping):
        raise ValueError("saturation ATP candidate has no structured proof trace")
    expected_source = render_replay_source(
        erasure.goal,
        proof_trace,
        replay_artifact.theorem_name,
    ).encode("utf-8")
    trace_bytes = json.dumps(
        proof_trace, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    if replay_artifact.trace_sha256 != "sha256:" + hashlib.sha256(
        trace_bytes
    ).hexdigest():
        raise ValueError("Lean replay trace digest does not match the ATP candidate")
    source_path = replay_artifact.source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"Lean replay source artifact is missing: {source_path}")
    source_digest = "sha256:" + hashlib.sha256(source_path.read_bytes()).hexdigest()
    if replay_artifact.source_sha256 != source_digest:
        raise ValueError("Lean replay source digest does not match its saved artifact")
    if source_path.read_bytes() != expected_source:
        raise ValueError(
            "Lean replay source does not encode the exact proposition and ATP trace"
        )
    if replay_artifact.sorry_detected:
        raise ValueError("Lean replay artifact contains sorryAx")

    evidence = replay_artifact.to_evidence()
    if evidence.formal is not Formal.KERNEL:
        raise ValueError("Lean replay artifact did not produce kernel evidence")
    node.evidence = evidence
    node.provenance = Provenance(
        source_span=erasure.source_ref,
        extraction_confidence=node.provenance.extraction_confidence,
        producing_attempt=f"ATP trace {replay_artifact.trace_sha256}",
        kernel_artifact=replay_artifact.source_sha256,
    )
    plan.metadata["replay_artifact"] = {
        "source_path": str(replay_artifact.source_path),
        "source_sha256": replay_artifact.source_sha256,
        "goal_sha256": replay_artifact.goal_sha256,
        "trace_sha256": replay_artifact.trace_sha256,
        "environment_sha256": replay_artifact.environment_sha256,
        "lean_version": replay_artifact.lean_version,
        "replayed_at": replay_artifact.replayed_at,
        "sorry_detected": replay_artifact.sorry_detected,
    }
    plan.metadata["commit_gate"] = {
        "status": "not-submitted",
        "reason": "Lean replay evidence is local; persistent-atp acceptance is separate",
    }


def _required_string(data: Mapping[str, Any], key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"source.{key} must be a non-empty string")
    return value.strip()


def _decode_ground_fact(value: object) -> Shape:
    if not isinstance(value, dict):
        raise ValueError("each initial_state fact must be an object")
    head = value.get("head")
    args = value.get("args")
    if (
        not isinstance(head, str)
        or head not in _PREDICATE_IDS
        or not isinstance(args, list)
        or not all(isinstance(arg, str) and arg for arg in args)
    ):
        raise ValueError(f"unsupported initial_state fact: {value!r}")
    fact = Shape(head, tuple(Const(arg) for arg in args))
    _validate_saturation_fact(fact)
    return fact


def _validate_saturation_fact(fact: object) -> None:
    if not isinstance(fact, Shape) or fact.head not in _PREDICATE_IDS:
        raise ValueError(f"unsupported saturation fact: {fact!r}")
    arities = {"ClaimStatus": 3, "DependsOn": 3, "Tainted": 2}
    if len(fact.args) != arities[fact.head] or not all(
        isinstance(argument, Const) for argument in fact.args
    ):
        raise ValueError(f"saturation facts must be ground with valid arity: {fact!r}")


def _constant_arguments(value: object) -> set[str]:
    if isinstance(value, Shape):
        return {
            argument.value for argument in value.args if isinstance(argument, Const)
        }
    return set()


def _encode_fact(fact: Shape, identifiers: Mapping[str, int]) -> tuple[int, int, int, int]:
    _validate_saturation_fact(fact)
    args = [identifiers[arg.value] for arg in fact.args]
    if fact.head in {"ClaimStatus", "DependsOn"}:
        return (_PREDICATE_IDS[fact.head], args[0], args[1], args[2])
    return (_PREDICATE_IDS[fact.head], args[0], args[1], 0)


def _saturate_taint_rules(
    initial_state: tuple[Shape, ...],
    identifiers: Mapping[str, int],
) -> tuple[tuple[Shape, ...], ...]:
    from tpps.domains.rewriting import match_and_step

    state = frozenset(initial_state)
    states = [tuple(sorted(state, key=repr))]
    variables_per_rule = 3
    bound = len(identifiers) ** variables_per_rule * 2
    for _ in range(bound + 1):
        next_state = set(state)
        for rule in taint_saturation_rules():
            for _, transition in match_and_step(state, rule):
                next_state.update(transition)
        if next_state == set(state):
            return tuple(states)
        if len(next_state) <= len(state):
            raise RuntimeError("taint saturation execution violated add-only progress")
        state = frozenset(next_state)
        states.append(tuple(sorted(state, key=repr)))
    raise RuntimeError(
        "taint saturation execution exceeded its finite ground-instance bound "
        f"({bound}); snapshot or rule semantics are inconsistent"
    )


def _render_saturation_goal(
    domain_ids: list[int],
    refuted_id: int,
    encoded_states: tuple[tuple[tuple[int, int, int, int], ...], ...],
) -> str:
    fact_type = "Nat × Nat × Nat × Nat"
    domain = _render_nat_list(domain_ids)
    states = [_render_fact_list(state) for state in encoded_states]
    state_terms = " ∧ ".join(
        f"(sameFacts (step {before}) {after} = true)"
        for before, after in zip(states, states[1:])
    )
    if not state_terms:
        state_terms = f"(sameFacts (step {states[0]}) {states[0]} = true)"
    else:
        state_terms += f" ∧ (sameFacts (step {states[-1]}) {states[-1]} = true)"
    return (
        f"let domain : List Nat := {domain}; "
        f"let sameFacts : List ({fact_type}) → List ({fact_type}) → Bool := "
        "fun left right => "
        "(left.all fun fact => right.contains fact) && "
        "(right.all fun fact => left.contains fact); "
        f"let step : List ({fact_type}) → List ({fact_type}) := fun state => "
        "let tau1 := domain.flatMap fun proof => "
        "domain.flatMap fun claim => domain.flatMap fun dependent => "
        f"if state.contains (0, proof, claim, {refuted_id}) && "
        "state.contains (1, proof, dependent, claim) "
        "then [(2, proof, dependent, 0)] else []; "
        "let tau2 := domain.flatMap fun proof => "
        "domain.flatMap fun claim => domain.flatMap fun dependent => "
        "if state.contains (2, proof, claim, 0) && "
        "state.contains (1, proof, dependent, claim) "
        "then [(2, proof, dependent, 0)] else []; "
        "(state ++ tau1 ++ tau2).eraseDups; "
        f"{state_terms}"
    )


def _render_nat_list(values: list[int]) -> str:
    return "[" + ", ".join(str(value) for value in values) + "]"


def _render_fact_list(
    facts: tuple[tuple[int, int, int, int], ...],
) -> str:
    return "[" + ", ".join(
        f"({predicate}, {proof}, {first}, {second})"
        for predicate, proof, first, second in facts
    ) + "]"

