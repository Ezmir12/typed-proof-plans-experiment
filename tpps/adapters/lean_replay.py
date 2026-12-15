"""Independent Lean replay for proof-search tactic traces."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Mapping
from uuid import uuid4

from tpps.adapters.mathematics_ai_atp import LeanGoal
from tpps.core.evidence import Evidence, Formal


class LeanReplayError(RuntimeError):
    """Raised when a Lean candidate cannot be compiled or checked."""


_REPLAY_VERIFICATION_KEY = object()


_ALLOWED_LEAN_AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

_SUPPORTED_TACTICS = frozenset({
    "aesop", "assumption", "cases", "change", "constructor", "contradiction",
    "decide", "exact", "ext", "intro", "left", "linarith", "norm_num",
    "omega", "rfl", "rcases", "refine", "right", "ring", "rw",
    "simp", "simp_all", "solve_by_elim", "tauto", "trivial", "unfold",
})


@dataclass(frozen=True)
class LeanReplayArtifact:
    theorem_name: str
    source_path: Path
    source_sha256: str
    goal_sha256: str
    trace_sha256: str
    environment_sha256: str
    lean_version: str
    replayed_at: str
    sorry_detected: bool
    stdout: str
    _verification_key: object = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if self._verification_key is not _REPLAY_VERIFICATION_KEY:
            raise ValueError("Lean replay artifacts can only be created by the replay runner")

    def to_evidence(self) -> Evidence:
        """Create kernel evidence only for an artifact returned after Lean succeeds."""
        if self._verification_key is not _REPLAY_VERIFICATION_KEY:
            raise LeanReplayError("Lean replay artifact lacks compiler attestation")
        if self.sorry_detected:
            raise LeanReplayError("Lean replay artifact contains sorryAx")
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", self.environment_sha256):
            raise LeanReplayError("Lean replay artifact has an invalid environment digest")
        if not self.source_path.is_file():
            raise FileNotFoundError(f"Lean replay source artifact is missing: {self.source_path}")
        source_hash = hashlib.sha256(self.source_path.read_bytes()).hexdigest()
        if self.source_sha256 != "sha256:" + source_hash:
            raise LeanReplayError("Lean replay source changed after it was compiled")
        return Evidence(
            formal=Formal.KERNEL,
            kernel_system=self.lean_version,
            env_hash=self.environment_sha256,
        )


@dataclass(frozen=True)
class ProofSearchOutcome:
    """ATP search result plus optional independent Lean replay artifact."""

    run_id: str
    goal_sha256: str
    search_started_at: str
    search_completed_at: str
    search_result: Mapping[str, Any]
    search_artifact_path: Path
    search_artifact_sha256: str
    replay_artifact: LeanReplayArtifact | None

    @property
    def candidate_found(self) -> bool:
        return self.search_result.get("solved") is True

    @property
    def replayed(self) -> bool:
        return self.replay_artifact is not None


def _trace_tactics(trace: Mapping[str, Any]) -> list[str]:
    tactics: list[str] = []

    def visit(node: Mapping[str, Any]) -> None:
        goal_text = node.get("goal")
        if not isinstance(goal_text, str) or not goal_text.strip():
            raise ValueError("proof trace node must contain a non-empty goal")
        tactic = node.get("tactic")
        if not isinstance(tactic, str) or not tactic.strip():
            raise ValueError("proof trace node must contain a non-empty tactic")
        arguments = node.get("arguments", [])
        subgoals = node.get("subgoals", [])
        if not isinstance(arguments, list) or not all(
            isinstance(argument, str) for argument in arguments
        ):
            raise ValueError("proof trace arguments must be a list of strings")
        if not isinstance(subgoals, list) or not all(
            isinstance(subgoal, dict) for subgoal in subgoals
        ):
            raise ValueError("proof trace subgoals must be a list of objects")
        if tactic.strip() not in _SUPPORTED_TACTICS:
            raise ValueError(f"unsupported Lean tactic in ATP trace: {tactic!r}")
        command = " ".join([tactic, *arguments]).strip()
        if any(ord(ch) < 0x20 or ord(ch) > 0x7E for ch in command):
            raise ValueError("proof trace tactics must contain only printable ASCII characters")
        lowered = command.lower()
        if any(token in lowered for token in (
            "run_tac", "elab", "#eval", "unsafe", "io.", ";", "by ",
        )):
            raise ValueError("ATP tactic trace contains unsupported executable syntax")
        tactics.append(command)
        for subgoal in subgoals:
            visit(subgoal)

    visit(trace)
    return tactics


def _local_binders(hypotheses: tuple[str, ...]) -> str:
    declarations: list[str] = []
    seen: set[str] = set()
    for hypothesis in hypotheses:
        name, separator, proposition = hypothesis.partition(":")
        name = name.strip()
        proposition = proposition.strip()
        if (
            not separator
            or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", name)
            or not proposition
        ):
            raise ValueError(
                f"unsupported Lean hypothesis declaration: {hypothesis!r}"
            )
        if name in seen:
            raise ValueError(f"duplicate Lean hypothesis name: {name!r}")
        seen.add(name)
        declarations.append(f"({name} : {proposition})")
    return " ".join(declarations)


def render_replay_source(
    goal: LeanGoal,
    proof_trace: Mapping[str, Any],
    theorem_name: str,
) -> str:
    """Render the exact theorem source that is passed to the Lean compiler."""
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", theorem_name):
        raise ValueError(f"invalid Lean theorem name: {theorem_name!r}")
    if proof_trace.get("goal") != goal.proposition:
        raise ValueError("proof trace root does not match the submitted Lean goal")
    tactics = _trace_tactics(proof_trace)
    binder_text = _local_binders(goal.hypotheses)
    binders = f" {binder_text}" if binder_text else ""
    tactic_block = "\n".join(f"  {command}" for command in tactics)
    return (
        f"theorem {theorem_name}{binders} : {goal.proposition} := by\n"
        f"{tactic_block}\n"
        f"#print axioms {theorem_name}\n"
    )


def _digest_environment(
    project_root: Path,
    lean_version: str,
    compiler_command: tuple[str, ...],
) -> str:
    """Hash pinned Lean toolchain, compiler version, and project source/manifest files."""
    del compiler_command
    digest = hashlib.sha256()
    digest.update(lean_version.encode("utf-8"))
    digest.update(b"\0")
    included_names = {"lean-toolchain", "lakefile.toml", "lakefile.lean",
                      "lake-manifest.json"}
    files = [
        path for path in project_root.rglob("*")
        if path.is_file()
        and (
            path.name in included_names
            or path.suffix == ".lean"
        )
        and ".lake" not in path.relative_to(project_root).parts
    ]
    for path in sorted(files):
        digest.update(path.relative_to(project_root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def replay_tactic_trace(
    goal: LeanGoal,
    proof_trace: Mapping[str, Any],
    *,
    project_root: str | Path,
    artifact_dir: str | Path,
    theorem_name: str = "tpps_replayed_candidate",
) -> LeanReplayArtifact:
    """Replay an ATP trace with the pinned Lean compiler and save its source.

    The proposition is copied verbatim into the generated theorem. Hypotheses
    are emitted as theorem binders, matching the ATP API's local context.
    """
    root = Path(project_root).resolve()
    output_dir = Path(artifact_dir).resolve()
    if output_dir == root or root in output_dir.parents:
        raise ValueError("replay artifacts must be stored outside the Lean project root")
    if not (root / "lean-toolchain").is_file():
        raise FileNotFoundError(f"Lean toolchain pin missing from {root}")
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_']*", theorem_name):
        raise ValueError(f"invalid Lean theorem name: {theorem_name!r}")
    if proof_trace.get("goal") != goal.proposition:
        raise ValueError("proof trace root does not match the submitted Lean goal")

    has_lakefile = any(
        (root / name).is_file()
        for name in ("lakefile.toml", "lakefile.lean")
    )
    if has_lakefile:
        lake = shutil.which("lake")
        if lake is None:
            raise FileNotFoundError(
                "Lake is required to load dependencies for this Lean project"
            )
        compiler_command = (lake, "env", "lean")
    else:
        lean = shutil.which("lean")
        if lean is None:
            raise FileNotFoundError("Lean compiler is not available on PATH")
        compiler_command = (lean,)
    version_result = subprocess.run(
        [*compiler_command, "--version"],
        cwd=root,
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if version_result.returncode:
        raise LeanReplayError(
            f"could not identify Lean compiler: {version_result.stderr.strip()}"
        )
    lean_version = version_result.stdout.strip()
    if not lean_version:
        raise LeanReplayError("Lean compiler returned an empty version")
    toolchain = (root / "lean-toolchain").read_text(encoding="utf-8").strip()
    pinned_match = re.search(r":v?(\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?)$", toolchain)
    compiler_match = re.search(r"\bversion\s+([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)", lean_version)
    if pinned_match is None or compiler_match is None:
        raise LeanReplayError(
            "could not compare the pinned Lean toolchain with the compiler: "
            f"pin={toolchain!r}, compiler={lean_version!r}"
        )
    if pinned_match.group(1) != compiler_match.group(1):
        raise LeanReplayError(
            "Lean compiler does not match lean-toolchain: "
            f"pinned {pinned_match.group(1)}, found {compiler_match.group(1)}"
        )

    source = render_replay_source(goal, proof_trace, theorem_name)
    source_bytes = source.encode("utf-8")
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    goal_hash = goal.sha256.removeprefix("sha256:")
    trace_hash = hashlib.sha256(
        json.dumps(proof_trace, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    environment_hash = _digest_environment(
        root, lean_version, compiler_command
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    source_path = output_dir / f"{theorem_name}-{source_hash[:16]}.lean"
    if source_path.exists() and source_path.read_bytes() != source_bytes:
        raise FileExistsError(f"replay artifact path collision: {source_path}")
    source_path.write_bytes(source_bytes)

    replay_env = {
        key: os.environ[key]
        for key in ("PATH", "HOME", "ELAN_HOME", "TMPDIR")
        if key in os.environ
    }
    try:
        result = subprocess.run(
            [*compiler_command, str(source_path)],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
            env=replay_env,
        )
    except subprocess.TimeoutExpired as exc:
        raise LeanReplayError(
            f"Lean replay timed out; candidate source retained at {source_path}"
        ) from exc
    if result.returncode:
        raise LeanReplayError(
            f"Lean rejected the ATP proof trace in {source_path} "
            f"(exit {result.returncode}):\n{result.stdout}{result.stderr}"
        )
    compiler_output = result.stdout + result.stderr
    sorry_detected = "sorryAx" in compiler_output
    axioms_match = re.search(
        rf"'{re.escape(theorem_name)}'\s+depends on axioms:\s*\[([^\]]*)\]",
        compiler_output,
    )
    no_axioms_match = re.search(
        rf"'{re.escape(theorem_name)}'\s+does not depend on any axioms",
        compiler_output,
    )
    if no_axioms_match is not None:
        used_axioms: set[str] = set()
    elif axioms_match is not None:
        used_axioms = {
            item.strip() for item in axioms_match.group(1).split(",") if item.strip()
        }
    else:
        raise LeanReplayError(
            f"Lean did not return the expected axiom report for {theorem_name!r}"
        )
    disallowed_axioms = sorted(used_axioms - _ALLOWED_LEAN_AXIOMS)
    if sorry_detected or disallowed_axioms:
        raise LeanReplayError(
            f"Lean accepted the candidate with disallowed axioms "
            f"{disallowed_axioms or ['sorryAx']}: {source_path}"
        )

    return LeanReplayArtifact(
        theorem_name=theorem_name,
        source_path=source_path,
        source_sha256="sha256:" + source_hash,
        goal_sha256="sha256:" + goal_hash,
        trace_sha256="sha256:" + trace_hash,
        environment_sha256=environment_hash,
        lean_version=lean_version,
        replayed_at=datetime.now(timezone.utc).isoformat(),
        sorry_detected=sorry_detected,
        stdout=result.stdout,
        _verification_key=_REPLAY_VERIFICATION_KEY,
    )


def search_for_candidate(
    base_url: str,
    goal: LeanGoal,
    *,
    project_root: str | Path,
    artifact_dir: str | Path,
    budget: dict[str, Any] | None = None,
    request_timeout: float = 60.0,
) -> ProofSearchOutcome:
    """Search the exact goal and persist the returned result as speculative."""
    from tpps.adapters.mathematics_ai_atp import search_with_mathematics_ai_atp

    run_id = uuid4().hex
    search_started_at = datetime.now(timezone.utc).isoformat()
    root = Path(project_root).resolve()
    output_dir = Path(artifact_dir).resolve()
    if output_dir == root or root in output_dir.parents:
        raise ValueError("proof artifacts must be stored outside the Lean project root")
    result = search_with_mathematics_ai_atp(
        base_url,
        goal,
        budget=budget,
        timeout=request_timeout,
    )
    search_completed_at = datetime.now(timezone.utc).isoformat()
    serialized = json.dumps(
        {
            "stage": "speculative-atp-result",
            "run_id": run_id,
            "started_at": search_started_at,
            "completed_at": search_completed_at,
            "goal_sha256": goal.sha256,
            "goal": {
                "proposition": goal.proposition,
                "hypotheses": list(goal.hypotheses),
            },
            "result": result,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    search_hash = hashlib.sha256(serialized).hexdigest()
    output_dir.mkdir(parents=True, exist_ok=True)
    search_path = output_dir / f"atp-candidate-{search_hash[:16]}.json"
    if search_path.exists() and search_path.read_bytes() != serialized:
        raise FileExistsError(f"ATP artifact path collision: {search_path}")
    search_path.write_bytes(serialized)
    return ProofSearchOutcome(
        run_id=run_id,
        goal_sha256=goal.sha256,
        search_started_at=search_started_at,
        search_completed_at=search_completed_at,
        search_result=result,
        search_artifact_path=search_path,
        search_artifact_sha256="sha256:" + search_hash,
        replay_artifact=None,
    )


def replay_candidate(
    goal: LeanGoal,
    outcome: ProofSearchOutcome,
    *,
    project_root: str | Path,
    artifact_dir: str | Path,
) -> ProofSearchOutcome:
    """Replay one persisted ATP candidate; unsolved outcomes cannot be replayed."""
    if not outcome.candidate_found:
        raise ValueError("cannot replay an ATP result that did not find a candidate")
    if outcome.goal_sha256 != goal.sha256:
        raise ValueError("ATP candidate was produced for a different Lean goal")
    trace = outcome.search_result["proof_trace"]
    if not isinstance(trace, Mapping):
        raise ValueError("solved ATP response has no mapping proof_trace")
    if trace.get("goal") != goal.proposition:
        raise ValueError(
            "ATP proof trace root goal does not exactly match the submitted Lean goal"
        )
    root = Path(project_root).resolve()
    output_dir = Path(artifact_dir).resolve()
    artifact = replay_tactic_trace(
        goal,
        trace,
        project_root=root,
        artifact_dir=output_dir,
    )
    return replace(outcome, replay_artifact=artifact)


def search_and_replay(
    base_url: str,
    goal: LeanGoal,
    *,
    project_root: str | Path,
    artifact_dir: str | Path,
    budget: dict[str, Any] | None = None,
    request_timeout: float = 60.0,
) -> ProofSearchOutcome:
    """Search the exact goal, then independently replay any returned trace."""
    outcome = search_for_candidate(
        base_url,
        goal,
        project_root=project_root,
        artifact_dir=artifact_dir,
        budget=budget,
        request_timeout=request_timeout,
    )
    if not outcome.candidate_found:
        return outcome
    return replay_candidate(
        goal,
        outcome,
        project_root=project_root,
        artifact_dir=artifact_dir,
    )
