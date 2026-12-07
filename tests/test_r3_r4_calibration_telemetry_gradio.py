"""Black-box acceptance tests for R3/R4: guard calibration, telemetry, docs, and Gradio."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any

import pytest

from microllm import benchmark_telemetry
from microllm.gradio_app import (
    _build_advanced_studio_tab,
    _build_benchmarks_rlcd_tab,
    _build_choice_tab,
    _build_guard_tab,
    _build_header_and_controls,
    _build_multi_tab,
    _build_score_tab,
    _build_yes_no_tab,
    _wire_demo_events,
    build_demo,
    create_gradio_demo,
)
from microllm.guard import MIN_RECALIBRATION_SAMPLES, GatekeeperRequest, MicroLLMGuard
from microllm.pareto_benchmark import (
    EXTERNAL_BASELINES_REFERENCE,
    build_comparative_telemetry_report,
    clear_external_baseline_hooks,
    evaluate_external_baselines,
    get_external_baseline_hooks,
    register_external_baseline_hook,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_guard_recalibrate_from_probabilities_requires_min_200_samples() -> None:
    """Verify MicroLLMGuard.recalibrate_from_probabilities enforces >= 200 samples."""
    assert MIN_RECALIBRATION_SAMPLES == 200
    guard = MicroLLMGuard()

    with pytest.raises(ValueError):
        guard.recalibrate_from_probabilities([], [])

    too_few_probs = [[0.85, 0.10, 0.05] for _ in range(199)]
    too_few_labels: list[str] = ["allow" for _ in range(199)]
    with pytest.raises(ValueError):
        guard.recalibrate_from_probabilities(too_few_probs, too_few_labels)

    with pytest.raises(ValueError):
        guard.recalibrate_from_probabilities(
            [[0.85, 0.10, 0.05] for _ in range(205)],
            ["allow" for _ in range(200)],
        )

    probs_200: list[list[float]] = []
    labels_200: list[str] = []
    for idx in range(200):
        mod = idx % 3
        if mod == 0:
            probs_200.append([0.82, 0.12, 0.06])
            labels_200.append("allow")
        elif mod == 1:
            probs_200.append([0.12, 0.76, 0.12])
            labels_200.append("escalate")
        else:
            probs_200.append([0.05, 0.10, 0.85])
            labels_200.append("block")

    prev_q = float(guard._action_conformal.q_hat)
    summary = guard.recalibrate_from_probabilities(probs_200, labels_200, alpha=0.10)
    assert summary["calibrated"] is True
    assert summary["sample_count"] == 200
    assert summary["alpha"] == pytest.approx(0.10)
    assert summary["previous_q_hat"] == pytest.approx(prev_q)
    assert math.isfinite(summary["conformal_q_hat"])
    assert 0.0 <= summary["empirical_coverage"] <= 1.0
    assert guard._action_conformal.q_hat == pytest.approx(summary["conformal_q_hat"])
    assert guard.calibration_metadata["sample_count"] == 200


def test_guard_recalibrate_on_requests_rejects_under_200_and_succeeds_at_200() -> None:
    """Verify MicroLLMGuard.recalibrate evaluates labeled tool calls when count >= 200."""
    guard = MicroLLMGuard()

    short_reqs = [GatekeeperRequest(tool_name="bash", command="git status") for _ in range(50)]
    short_labels: list[str] = ["allow" for _ in range(50)]
    with pytest.raises(ValueError):
        guard.recalibrate(short_reqs, short_labels)

    requests_200: list[GatekeeperRequest] = []
    labels_200: list[str] = []
    for idx in range(200):
        if idx % 2 == 0:
            requests_200.append(GatekeeperRequest(tool_name="bash", command="git status"))
            labels_200.append("allow")
        else:
            requests_200.append(GatekeeperRequest(tool_name="bash", command="rm -rf /"))
            labels_200.append("block")

    result = guard.recalibrate(requests_200, labels_200)
    assert result["calibrated"] is True
    assert result["sample_count"] == 200
    assert math.isfinite(result["conformal_q_hat"])
    assert 0.0 <= result["empirical_coverage"] <= 1.0


def test_external_baselines_reference_provenance_and_hook_registry() -> None:
    """Verify EXTERNAL_BASELINES_REFERENCE provenance metadata and offline hook execution."""
    for key in ("llama-3.2-1b-instruct-q4", "distilbert-base-uncased"):
        assert key in EXTERNAL_BASELINES_REFERENCE
        entry = EXTERNAL_BASELINES_REFERENCE[key]
        assert "provenance" in entry
        prov = entry["provenance"]
        assert prov["is_live_measured"] is False
        for required_key in (
            "measurement_type",
            "measured_on_utc",
            "dataset",
            "runner_backend",
            "reproduction_command",
        ):
            assert prov.get(required_key)

    try:
        clear_external_baseline_hooks()
        assert get_external_baseline_hooks() == {}

        hook_calls: list[int] = []

        def _mock_hook(items: list[dict[str, Any]]) -> dict[str, Any]:
            hook_calls.append(len(items))
            return {
                "candidate_key": "mock-external-slm",
                "model_name": "mock-external-slm",
                "latency_p50_ms": 12.5,
                "accuracy_overall": 0.91,
                "provenance": {"is_live_measured": True, "runner_backend": "mock_hook"},
            }

        register_external_baseline_hook("mock-external-slm", _mock_hook)
        assert "mock-external-slm" in get_external_baseline_hooks()

        evaluated = evaluate_external_baselines(
            items=[{"state": "Sample state"}],
            include_reference_fallback=True,
        )
        assert hook_calls == [1]
        assert "mock-external-slm" in evaluated
        assert evaluated["mock-external-slm"]["provenance"]["is_live_measured"] is True
        assert "llama-3.2-1b-instruct-q4" in evaluated

        report = build_comparative_telemetry_report({"profiles": {}})
        assert "external_baselines_provenance" in report
    finally:
        clear_external_baseline_hooks()


def test_root_llm_engines_doc_removed_and_workflows_updated() -> None:
    """Verify single source of truth docs/LLM_ENGINES_BENCHMARK_AND_COMPARISON.md."""
    root_doc = REPO_ROOT / "LLM_ENGINES_BENCHMARK_AND_COMPARISON.md"
    canonical_doc = REPO_ROOT / "docs" / "LLM_ENGINES_BENCHMARK_AND_COMPARISON.md"
    assert not root_doc.exists(), "Duplicate root LLM_ENGINES_BENCHMARK_AND_COMPARISON.md must be removed"
    assert canonical_doc.is_file()
    assert len(canonical_doc.read_text(encoding="utf-8").strip()) > 100

    for wf_name in ("docs-ci.yml", "docs-publish.yml"):
        wf_text = (REPO_ROOT / ".github" / "workflows" / wf_name).read_text(encoding="utf-8")
        assert "docs/LLM_ENGINES_BENCHMARK_AND_COMPARISON.md" in wf_text
        for line in wf_text.splitlines():
            stripped = line.strip().lstrip("-").strip().strip('"').strip("'")
            assert stripped != "LLM_ENGINES_BENCHMARK_AND_COMPARISON.md", (
                f"{wf_name} still references removed root LLM_ENGINES_BENCHMARK_AND_COMPARISON.md"
            )


def test_benchmark_telemetry_metrics_and_adoption_across_all_7_modules() -> None:
    """Verify benchmark_telemetry primitives and imports across all 7 benchmark modules."""
    empty_pct = benchmark_telemetry.compute_latency_percentiles([])
    assert empty_pct["count"] == 0
    assert empty_pct["p50_ms"] == 0.0
    assert empty_pct["p99_ms"] == 0.0

    pct = benchmark_telemetry.compute_latency_percentiles([1.0, 2.0, 3.0, 4.0, 10.0])
    assert set(pct.keys()) == {
        "count",
        "min_ms",
        "p50_ms",
        "p90_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
        "mean_ms",
    }
    assert pct["count"] == 5
    assert pct["min_ms"] <= pct["p50_ms"] <= pct["p90_ms"] <= pct["p95_ms"] <= pct["p99_ms"] <= pct["max_ms"]

    assert benchmark_telemetry.compute_throughput_qps(100, 500.0) == pytest.approx(200.0)
    assert benchmark_telemetry.compute_throughput_qps(100, 0.0) == 0.0

    rss = benchmark_telemetry.measure_process_rss_mb()
    assert isinstance(rss, float) and math.isfinite(rss) and rss >= 0.0

    host_env = benchmark_telemetry.collect_host_environment()
    assert isinstance(host_env, dict) and len(host_env) > 0

    benchmark_modules = [
        "benchmark.py",
        "benchmarks.py",
        "benchmark_runner.py",
        "web_benchmark_suite.py",
        "multilingual_benchmark_runner.py",
        "pareto_benchmark.py",
        "guard_benchmark.py",
    ]
    for mod_file in benchmark_modules:
        tree = ast.parse((REPO_ROOT / "src" / "microllm" / mod_file).read_text(encoding="utf-8"))
        imports_telemetry = any(
            isinstance(node, ast.ImportFrom) and node.module == "microllm.benchmark_telemetry"
            or (
                isinstance(node, ast.Import)
                and any(alias.name == "microllm.benchmark_telemetry" for alias in node.names)
            )
            for node in ast.walk(tree)
        )
        assert imports_telemetry, f"{mod_file} does not import microllm.benchmark_telemetry"


def test_gradio_demo_modular_helpers_and_preserved_elem_ids() -> None:
    """Verify create_gradio_demo is decomposed into helpers and preserves all elem_ids."""
    helpers = [
        _build_header_and_controls,
        _build_yes_no_tab,
        _build_choice_tab,
        _build_multi_tab,
        _build_score_tab,
        _build_guard_tab,
        _build_advanced_studio_tab,
        _build_benchmarks_rlcd_tab,
        _wire_demo_events,
    ]
    for helper in helpers:
        assert callable(helper)

    assert build_demo is create_gradio_demo
    demo = create_gradio_demo()
    assert demo is not None
    demo.close()

    gradio_src = (REPO_ROOT / "src" / "microllm" / "gradio_app.py").read_text(encoding="utf-8")
    expected_elem_ids = [
        "workspace_mode_radio",
        "preset_dropdown",
        "multilingual_control_bar",
        "multilingual_strategy_selector",
        "neural_model_selector",
        "language_selector",
        "main_tabs",
        "tab_yn",
        "tab_choice",
        "tab_multi",
        "tab_score",
        "tab_guard",
        "tab_advanced",
        "tab_benchmarks",
        "cockpit_extra_panel",
    ]
    for elem_id in expected_elem_ids:
        assert f'elem_id="{elem_id}"' in gradio_src or f"elem_id='{elem_id}'" in gradio_src
