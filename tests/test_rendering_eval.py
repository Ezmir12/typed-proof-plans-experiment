"""Tests for multi-register rendering and research evaluation protocols."""
import json
import pytest

from tpps.adapters.render import Register, lint_rendered, render
from tpps.core.evidence import Evidence, Formal
from tpps.core.plan import Layer, MethodInstance, Plan, StmtNode
from tpps.core.stmt import Shape, Stmt, Var
from tpps.eval.reports import export_metrics_json, generate_markdown_report
from tpps.eval.runners import (
    EvalReport,
    run_all_evaluations,
    run_auxiliary_synthesis_eval,
    run_drift_detection_eval,
    run_extraction_fidelity_eval,
    run_induction_ablation_eval,
    run_negative_transfer_eval,
    run_rendering_fidelity_eval,
)
from tpps.domains.rewriting import strategy_independence_cast_plan
from tpps.examples import fta_plan

CANONICAL_LEAN4_ENVIRONMENT_HASH = "sha256:7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069"


# --- Rendering Tests ---


def test_render_textbook_vs_annotated_gating():
    plan = Plan("gated-register-derivation")
    plan.add_stmt(StmtNode("target", Stmt(shape=Shape("Theorem"))))
    requirement = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)

    # When target is NOT closed, textbook register is safely gated to annotated
    text_open = render(plan, "target", requirement, register=Register.TEXTBOOK)
    assert "Status of target: OPEN: obligations remain" in text_open

    # When target IS closed with required formal evidence, textbook register is allowed
    plan.stmts["target"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)
    text_closed = render(plan, "target", requirement, register=Register.TEXTBOOK)
    assert "Status of target" not in text_closed
    assert "We show Theorem." in text_closed


def test_render_discourse_templates():
    plan = fta_plan()
    # Seed base axioms with kernel evidence so plan closes
    plan.stmts["poly"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)
    plan.stmts["no-root"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)
    plan.stmts["holo-g"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)
    plan.stmts["bounded-g"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)
    plan.stmts["const-g"].evidence = Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH)

    rendered = render(
        plan,
        "const-g",
        Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH),
        Register.ANNOTATED,
    )

    # Verify discourse elements appear
    assert "Consider the auxiliary function" in rendered
    assert "Suppose, for contradiction" in rendered


def test_render_bypass_cast_warning_never_smoothed():
    plan = strategy_independence_cast_plan()
    rendered = render(
        plan,
        "cast-Equiv",
        Evidence(formal=Formal.KERNEL, env_hash=CANONICAL_LEAN4_ENVIRONMENT_HASH),
        Register.ANNOTATED,
    )

    # Cast warning must explicitly state that the claim is not yet established
    assert "This does not yet establish the original claim" in rendered
    assert "remains open" in rendered

    # Lint must pass without eliding cast
    issues = lint_rendered(rendered, plan)
    assert "cast elided" not in issues


# --- Research Evaluation Protocol Tests ---


def test_run_all_evaluations_and_report_generation():
    reports = run_all_evaluations(
        ablation_results={
            "dep-graph": 0.25,
            "prose-embeddings": 0.40,
            "anti-unif-alone": 0.65,
            "anti-unif+completion": 0.95,
        },
        formal_closure={"rewriting": (8, 8), "complex-analysis": (6, 6)},
        work_reduction=(100.0, 24.0),
        residual_ratings=[4.8, 5.0, 4.5, 4.9],
    )
    assert len(reports) == 9

    # Check that all protocols passed
    for protocol_name, evaluation_report in reports.items():
        assert isinstance(evaluation_report, EvalReport)
        assert evaluation_report.passed, f"Protocol {protocol_name} failed: {evaluation_report.metrics}"

    # Verify Markdown report formatting with provenance
    markdown_report = generate_markdown_report(reports)
    assert "# Proof Planning System: Evaluation Benchmark Report" in markdown_report
    assert "Commit:" in markdown_report and "Corpus:" in markdown_report
    assert "Source:" in markdown_report and "Results:" in markdown_report
    assert "Version:" in markdown_report
    assert "| **extraction-fidelity** |" in markdown_report
    assert "| **rendering-fidelity** |" in markdown_report
    assert "| **drift-detection** |" in markdown_report
    assert "| **induction-ablation** |" in markdown_report
    assert "✓ PASS" in markdown_report

    # Verify JSON metrics export with provenance
    exported_json = export_metrics_json(reports)
    parsed_metrics = json.loads(exported_json)
    assert "provenance" in parsed_metrics
    provenance = parsed_metrics["provenance"]
    assert {
        "git_commit", "corpus_sha256", "source_tree_sha256",
        "evaluation_results_sha256", "timestamp_utc", "tpps_version",
        "seed", "configuration",
    } <= set(provenance)
    assert len(provenance["git_commit"]) >= 40
    assert len(provenance["corpus_sha256"]) == len("sha256:") + 64
    assert len(provenance["source_tree_sha256"]) == len("sha256:") + 64
    assert provenance["seed"] is None
    assert provenance["configuration"]["protocols"] == sorted(reports)
    assert "extraction_fidelity" in parsed_metrics
    assert parsed_metrics["induction_ablation"]["metrics"]["strict_win"] is True


def test_eval_induction_ablation_strict_win():
    # Theorem 6 4-way ablation
    evaluation_report = run_induction_ablation_eval({
        "dep-graph": 0.20,
        "prose-embeddings": 0.35,
        "anti-unif-alone": 0.60,
        "anti-unif+completion": 0.95,
    })
    assert evaluation_report.passed
    assert evaluation_report.metrics["strict_win"] is True


def test_eval_drift_detection_catches_all_casts():
    evaluation_report = run_drift_detection_eval()
    assert evaluation_report.passed
    assert evaluation_report.metrics["cast_rate"] == 1.0


def test_eval_negative_transfer_blocks_all_false_analogies():
    evaluation_report = run_negative_transfer_eval()
    assert evaluation_report.passed
    assert evaluation_report.metrics["blocked_rate"] == 1.0


def test_render_or_alternatives_textbook_folding_and_reextract():
    from tpps.adapters.render import Register, deterministic_reextract, render
    from tpps.core.evidence import Certified, Evidence
    from tpps.core.plan import MethodInstance, Plan, StmtNode
    from tpps.core.stmt import Shape, Stmt, Var

    plan = Plan("or-render")
    plan.add_stmt(StmtNode("p1", Stmt(shape=Shape("Prem", (Var("x"),))),
                           evidence=Evidence(certified=Certified.CERTIFIED)))
    plan.add_stmt(StmtNode("c", Stmt(shape=Shape("Goal", (Var("x"),))),
                           evidence=Evidence(certified=Certified.CERTIFIED)))
    plan.add_inst(MethodInstance("i1", "MethodA", ["p1"], "c"))
    plan.add_inst(MethodInstance("i2", "MethodB", ["p1"], "c"))

    text = render(plan, "c", Evidence(certified=Certified.CERTIFIED), Register.TEXTBOOK)
    assert "Alternatively, MethodB derives Goal" in text
    lint = deterministic_reextract(text, plan)
    assert lint["structural_roundtrip_consistency"] == 1.0


def test_computed_evaluations_and_llm_hole_boundaries():
    import json
    from tpps.adapters.llm import LlmClient
    from tpps.adapters.llm_extract import draft_method_description, elaborate_typed_hole
    from tpps.core.evidence import Formal
    from tpps.core.plan import Layer, Plan, StmtNode
    from tpps.core.schema import TrustStatus
    from tpps.core.stmt import Const, Shape, Stmt, Var
    from tpps.domains import complex_analysis as CA, rewriting as RW
    from tpps.eval.runners import (
        HUMAN_EVALUATION_TAGS,
        SearchCounter,
        compute_auxiliary_synthesis_from_plans,
        compute_drift_detection_from_plans,
        compute_induction_ablation,
        residual_wellformedness,
        run_auxiliary_synthesis_eval,
        run_drift_detection_eval,
        run_induction_ablation_eval,
        run_work_reduction_eval,
    )
    from tpps.reasoning.backward_chain import TypedResidual, classify_residual
    from tpps.reasoning.induce import LibraryLemma

    # SearchCounter + computed ablation on real rewriting plans (including held-out pair)
    counter = SearchCounter()
    counter.record_before(20)
    counter.record_after(4)
    assert run_work_reduction_eval(counter.steps_before, counter.steps_after).passed

    def _sat_plan(pid: str, tag: str, rules, active_domain, initial_state) -> Plan:
        p = Plan(pid)
        p.add_stmt(StmtNode("t", Stmt(shape=Shape("Terminates", (Const(tag),), regime="finite-active", sort="RelSpace"))))
        p.metadata["mm2_rules"] = rules
        p.metadata["active_domain"] = active_domain
        p.metadata["initial_state"] = initial_state
        return p

    lemma = LibraryLemma(
        id="FADS",
        schema_ref="FiniteActiveDomainSaturation",
        required_conditions=("finite", "headed-antecedents", "extensional-antecedents",
                             "flat-consequents", "ext-range-restricted", "no-remove"),
        conclusion_template=Shape("Terminates", (Var("R"),), regime="finite-active", sort="RelSpace"),
    )
    p1 = _sat_plan(
        "p1", "R1", RW.taint_saturation_rules(),
        (Const("p1"), Const("c1"), Const("c2"), Const("refuted")),
        (Shape("ClaimStatus", (Const("p1"), Const("c1"), Const("refuted"))),),
    )
    p2 = _sat_plan(
        "p2", "R2", RW.transitive_closure_rules(),
        (Const("n1"), Const("n2"), Const("n3")),
        (Shape("Edge", (Const("n1"), Const("n2"))),),
    )
    p3 = _sat_plan(
        "p3", "R3", RW.two_hop_reachability_rules(),
        (Const("u1"), Const("u2"), Const("u3")),
        (Shape("Link", (Const("u1"), Const("u2"))),),
    )
    ablation = compute_induction_ablation([(p1, p2, lemma), (p2, p3, lemma)])
    assert run_induction_ablation_eval(ablation).passed

    # Computed drift & auxiliary synthesis from actual Plan objects
    drift_records = compute_drift_detection_from_plans([RW.strategy_independence_cast_plan()])
    assert run_drift_detection_eval(drift_records).passed
    aux_records = compute_auxiliary_synthesis_from_plans([CA.build_auxiliary_division_plan()])
    assert run_auxiliary_synthesis_eval(aux_records).passed

    # Structural residual classification + human tags
    r = TypedResidual(Shape("G", ()), origin_schema="cycle")
    assert classify_residual(TypedResidual(r.shape, r.origin_schema, critic_class="bad decomposition")) == "bad decomposition"
    assert residual_wellformedness([TypedResidual(Shape("G", ()), "cycle", critic_class="bad decomposition")]) == 1.0
    assert HUMAN_EVALUATION_TAGS["naturalness"] == "human-rating-required"

    # Offline LLM elaborate & draft_method boundaries
    class _StubLlm(LlmClient):
        def extract(self, prose: str) -> str:
            return "{}"

        def elaborate(self, typed_hole: str) -> str:
            return json.dumps({"head": "ZeroOrderGe", "sort": "Prop", "sketch": "g := f/h"})

        def draft_method(self, examples: str) -> str:
            return "Saturation over finite active domain."

    class _BadLlm(_StubLlm):
        def elaborate(self, typed_hole: str) -> str:
            return "not-json"

    stub = _StubLlm()
    target_plan = Plan("hole-test")
    hole_node = elaborate_typed_hole(stub, Shape("Hole", (Var("f"),)), target_plan)
    assert hole_node.layer is Layer.SPECULATIVE
    assert hole_node.evidence.formal is Formal.NONE
    with pytest.raises(ValueError, match="rejected by typecheck"):
        elaborate_typed_hole(_BadLlm(), Shape("Hole", (Var("f"),)), target_plan)

    strat = CA.circle_exhaustion_strategy()
    desc = draft_method_description(stub, strat)
    assert "Saturation" in desc
    assert p1.stmts["t"].evidence.formal is Formal.NONE
    assert TrustStatus.CANDIDATE.value == "candidate"

