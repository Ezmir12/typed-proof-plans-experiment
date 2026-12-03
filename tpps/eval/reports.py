"""Research evaluation reporting and metric export with provenance."""
from __future__ import annotations

import hashlib
import json
import subprocess
import tomllib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from .runners import EvalReport


def _git_commit() -> str:
    root = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True, timeout=5, check=True, cwd=root,
    )
    revision = result.stdout.strip()
    if len(revision) < 40 or any(char not in "0123456789abcdef" for char in revision):
        raise ValueError(f"git returned an invalid source revision: {revision!r}")
    return revision


def _corpus_hash() -> str:
    corpus_path = Path(__file__).resolve().parent / "corpus.py"
    if not corpus_path.is_file():
        raise FileNotFoundError(f"evaluation corpus source is missing: {corpus_path}")
    return "sha256:" + hashlib.sha256(corpus_path.read_bytes()).hexdigest()


def _source_tree_hash() -> str:
    root = Path(__file__).resolve().parents[2]
    source_root = root / "tpps"
    digest = hashlib.sha256()
    for path in sorted(source_root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return "sha256:" + digest.hexdigest()


def _project_version() -> str:
    project_file = Path(__file__).resolve().parents[2] / "pyproject.toml"
    with project_file.open("rb") as stream:
        project = tomllib.load(stream)
    version = project.get("project", {}).get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("pyproject.toml must define a non-empty project version")
    return version


def build_provenance(
    reports: Mapping[str, EvalReport],
    *,
    seed: int | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture execution provenance for evaluation reports."""
    report_configuration = (
        dict(configuration)
        if configuration is not None
        else {"protocols": sorted(reports)}
    )
    serialized_reports = {
        key: reports[key].to_dict() for key in sorted(reports)
    }
    results_hash = hashlib.sha256(json.dumps(
        serialized_reports, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return {
        "git_commit": _git_commit(),
        "corpus_sha256": _corpus_hash(),
        "evaluation_results_sha256": "sha256:" + results_hash,
        "source_tree_sha256": _source_tree_hash(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tpps_version": _project_version(),
        "seed": seed,
        "configuration": report_configuration,
    }


def generate_markdown_report(
    reports: dict[str, EvalReport],
    *,
    seed: int | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> str:
    """Generate a publication-grade GitHub Flavored Markdown evaluation report."""
    prov = build_provenance(reports, seed=seed, configuration=configuration)
    lines: list[str] = [
        "# Proof Planning System: Evaluation Benchmark Report",
        "",
        f"> Commit: `{prov['git_commit']}` | Corpus: `{prov['corpus_sha256']}` | Results: `{prov['evaluation_results_sha256']}` | Source: `{prov['source_tree_sha256']}` | Timestamp: `{prov['timestamp_utc']}` | Seed: `{prov['seed']}`",
        f"> Version: `{prov['tpps_version']}` | Configuration: `{json.dumps(prov['configuration'], sort_keys=True)}`",
        "",
        "Evaluation results across automated proof-planning verification and reasoning metrics:",
        "",
        "| Evaluation Protocol | Key Metric | Result | Status |",
        "| :--- | :--- | :--- | :--- |",
    ]

    for evaluation_report in reports.values():
        protocol_name = evaluation_report.protocol
        passed_badge = "✓ PASS" if evaluation_report.passed else "✗ FAIL"
        # Extract primary metric
        primary_metric = "N/A"
        if "overall" in evaluation_report.metrics:
            primary_metric = f"Overall = {evaluation_report.metrics['overall']:.2%}"
        elif "clean_rate" in evaluation_report.metrics:
            primary_metric = f"Clean Rate = {evaluation_report.metrics['clean_rate']:.2%}"
        elif "cast_rate" in evaluation_report.metrics:
            primary_metric = f"Cast Rate = {evaluation_report.metrics['cast_rate']:.2%}"
        elif "strict_win" in evaluation_report.metrics:
            primary_metric = f"Strict Win = {evaluation_report.metrics['strict_win']}"
        elif "matching_rate" in evaluation_report.metrics:
            primary_metric = f"Matching Rate = {evaluation_report.metrics['matching_rate']:.2%}"
        elif "blocked_rate" in evaluation_report.metrics:
            primary_metric = f"Blocked Rate = {evaluation_report.metrics['blocked_rate']:.2%}"
        elif "reduction_ratio" in evaluation_report.metrics:
            primary_metric = f"Reduction = {evaluation_report.metrics['reduction_ratio']:.1%}"
        elif "mean_rating" in evaluation_report.metrics:
            primary_metric = f"Mean Rating = {evaluation_report.metrics['mean_rating']:.2f}/5.0"

        lines.append(f"| **{protocol_name}** | {primary_metric} | `{evaluation_report.metrics}` | **{passed_badge}** |")

    lines.extend([
        "",
        "## Evaluation Protocol Details",
        "",
    ])

    for evaluation_report in reports.values():
        lines.append(f"### {evaluation_report.protocol}")
        lines.append(f"- **Passed**: {evaluation_report.passed}")
        lines.append(f"- **Notes**: {evaluation_report.notes}")
        lines.append(f"- **Detailed Metrics**: `{json.dumps(evaluation_report.metrics)}`")
        lines.append("")

    return "\n".join(lines)


def export_metrics_json(
    reports: dict[str, EvalReport],
    *,
    seed: int | None = None,
    configuration: Mapping[str, Any] | None = None,
) -> str:
    """Serialize all evaluation results and execution provenance into JSON."""
    payload: dict[str, Any] = {
        "provenance": build_provenance(
            reports, seed=seed, configuration=configuration),
    }
    for protocol_identifier, report in reports.items():
        payload[protocol_identifier] = report.to_dict()
    return json.dumps(payload, indent=2)

