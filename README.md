# Typed Proof Plans

**A typed intermediate representation for creative mathematical reasoning and automated theorem proving.**

---

## Overview

Typed Proof Plans (`tpps`) represent mathematical reasoning as structured, typed proof graphs rather than unstructured prose or low-level kernel proof terms. A plan tracks typed statements, method schemas and instances, premises, open obligations, plan-relative roles, certificates, provenance, and five-dimensional evidence (`Formal`, `Certified`, `Reviewed`, `Empirical`, `Fresh`), keeping speculative or language-model ideas strictly separate from kernel-verified proofs.

## Architecture

- **`tpps/core/`**: Typed statements, method schemas, plan typechecking (`check_plan`), evidence aggregation, inconsistency propagation, and support closure (`close_plan`).
- **`tpps/reasoning/`**: Backward chaining to `TypedResidual` records, structural residual classification, anti-unification (LGG), library-lemma completion, deletion-failure refinement, and `FailureCertificate` / `BarrierConjecture` proposals.
- **`tpps/adapters/`**:
  - `kernel.py`: Exact, float-free certificate checkers (`lpo`, `polyinterp`, `domain-calculus`, `symbolic-regularity`, `asymptotics`, `critical-pairs`).
  - `lean_replay.py`: Independent Lean 4 replay against `lean_project`, `sorryAx` rejection, and pinned environment hashing.
  - `mathematics_ai_atp.py`: HTTP client for `Mathematics-ai-atp`, failure-to-`TypedResidual` conversion, and PLN quarantine.
  - `persistent_atp.py`: Lease-backed `CommitGate` submission and `MORK` atom projection via `persistent-atp`.
- **`tpps/domains/`**: Rewriting (`WFMeasure`, `LPO`, `PolyInterp`, `FiniteActiveDomainSaturation`, `OneWayDeleteSaturation`, etc.) and complex analysis (`CircleExhaustion`, etc.) schema libraries.
- **`tpps/main.py`**: Unified `tpps` CLI (`plan`, `prove`, `verify`).

## Setup

Requires Python 3.13+, [`uv`](https://docs.astral.sh/uv/), and Lean 4 (`lean` and `lake` on `PATH`) for formal replay.

```bash
uv sync
uv sync --extra commit-gate  # optional: CommitGate and MORK projection
```

## Usage

### End-to-End Walkthrough (`WFMeasure`)

Run the executable example demonstrating schema typechecking, open vs. discharged obligations, failure rejection, evidence closure, and `CommitGate` + `MORK` export:

```bash
uv run python examples/wfmeasure_end_to_end.py
```

### CLI

```bash
# Plan from a natural-language statement (uses OPENAI_API_KEY, or TPPS_EXTRACTOR=demo)
uv run tpps plan "<statement>"

# Prove a Lean 4 goal via Mathematics-ai-atp or explicit tactics
uv run tpps prove "<proposition>" --atp-url http://127.0.0.1:8000
uv run tpps prove "<proposition>" --tactic "<step>"

# Verify a certificate JSON file
uv run tpps verify <certificate.json>
```

Pass `--commit-gate-db .tpps-runs/gate.sqlite` to `plan` or `prove` to commit verified plans to `CommitGate` and project them to `MORK` (`uv run tpps --help` for all options).

### Tests

```bash
uv run pytest -rs -q
```

Live LLM tests in `tests/test_phase1_llm.py` are skipped unless `TPPS_RUN_LIVE_TESTS=1` and a funded API key are set.

## Implementation Status & Scope

- **Implemented:** Typed proof-plan core and closure; all six exact certificate checkers; Lean 4 replay and `sorryAx` / environment verification; `CommitGate` + `MORK` export; failure capture (`TypedResidual`, `FailureCertificate`, `propose_barrier`) and sharper-subgoal retries; unified `tpps` CLI.
- **Scoped / Partial:** Method induction completes LGGs against registered `LibraryLemma` templates rather than inventing arbitrary schemas from scratch; plan-level closure stays at `Formal.NONE` until a schema itself is `KERNEL_VERIFIED`; Lean saturation erasure replays bounded snapshots rather than general metatheorems; live neural ATP search (`--atp-url`) requires `Mathematics-ai-atp` running separately with `--extra accepted-gnn` and its `lean_project` built.
- **Future Work:** Open-ended schema invention without library templates, Lean-verified soundness theorems for every library schema, and full multi-domain empirical evaluation runs.
