"""Tests verifying newcomer-friendly README, metadata, and portal positioning (Issue #299)."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import time

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    import tomli as tomllib  # type: ignore[no-redef]

from microllm import evaluate_tool_call

REPO_ROOT = Path(__file__).resolve().parents[1]
README_PATH = REPO_ROOT / "README.md"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
MKDOCS_PATH = REPO_ROOT / "mkdocs.yml"
PORTAL_INDEX_PATH = REPO_ROOT / "docs" / "index.md"
PACKAGE_INIT_PATH = REPO_ROOT / "src" / "microllm" / "__init__.py"

JARGON_TERMS: tuple[str, ...] = (
    "JevCompat",
    "AnyJev",
    "StartLux",
    "OpenJev-RLCD",
)


def _extract_mkdocs_site_description(mkdocs_text: str) -> str:
    """Extract `site_description` from `mkdocs.yml` without requiring optional YAML loaders."""
    match = re.search(r"^site_description:\s*(.+?)\s*$", mkdocs_text, re.MULTILINE)
    assert match is not None, "mkdocs.yml must define site_description"
    raw_value = match.group(1).strip()
    if len(raw_value) >= 2 and raw_value[0] == raw_value[-1] and raw_value[0] in {"'", '"'}:
        return raw_value[1:-1]
    return raw_value


def _extract_frontmatter_description(markdown_text: str) -> str:
    """Extract YAML frontmatter `description` from a Markdown document."""
    fm_match = re.match(r"\A---\s*\r?\n(.*?)\r?\n---\s*(?:\r?\n|\Z)", markdown_text, re.DOTALL)
    assert fm_match is not None, "docs/index.md must include YAML frontmatter"
    desc_match = re.search(r"^description:\s*(.+?)\s*$", fm_match.group(1), re.MULTILINE)
    assert desc_match is not None, "docs/index.md frontmatter must define description"
    raw_value = desc_match.group(1).strip()
    if len(raw_value) >= 2 and raw_value[0] == raw_value[-1] and raw_value[0] in {"'", '"'}:
        return raw_value[1:-1]
    return raw_value


def _extract_pre_pitch_header_block(readme_text: str) -> str:
    """Return the README header slice before the first non-badge prose pitch paragraph."""
    lines = readme_text.splitlines()
    collected: list[str] = []
    seen_h1 = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# "):
            seen_h1 = True
            collected.append(line)
            continue
        if seen_h1 and stripped and not stripped.startswith(("<", "#", "![", "[![", "---")):
            break
        collected.append(line)
    return "\n".join(collected)


def test_plain_language_descriptions_across_metadata() -> None:
    """Verify package, portal, and module summary descriptions use plain English without internal jargon."""
    pyproject_data = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    pyproject_desc = str(pyproject_data["project"]["description"])
    mkdocs_desc = _extract_mkdocs_site_description(MKDOCS_PATH.read_text(encoding="utf-8"))
    portal_desc = _extract_frontmatter_description(PORTAL_INDEX_PATH.read_text(encoding="utf-8"))
    init_ast = ast.parse(PACKAGE_INIT_PATH.read_text(encoding="utf-8"))
    init_docstring = ast.get_docstring(init_ast) or ""

    descriptions = {
        "pyproject.toml [project].description": pyproject_desc,
        "mkdocs.yml site_description": mkdocs_desc,
        "docs/index.md frontmatter description": portal_desc,
        "src/microllm/__init__.py module docstring": init_docstring,
    }

    for label, text in descriptions.items():
        assert text.strip(), f"{label} must not be empty"
        lowered = text.lower()
        assert "cpu" in lowered, f"{label} should state CPU execution in plain English"
        assert "decision" in lowered, f"{label} should state decision-engine purpose in plain English"
        for jargon in JARGON_TERMS:
            assert jargon.lower() not in lowered, (
                f"{label} must use plain English instead of internal jargon {jargon!r}: {text!r}"
            )


def test_readme_first_screen_prioritizes_pitch_demo_guard_and_example() -> None:
    """Verify the README first screen stays compact and leads with demo, guard stats, and code example."""
    readme = README_PATH.read_text(encoding="utf-8")

    toc_marker = "## Table of Contents"
    why_marker = "## Why MicroLLM?"
    assert toc_marker in readme, "README.md must retain '## Table of Contents'"
    assert why_marker in readme, "README.md must retain '## Why MicroLLM?'"

    pre_pitch = _extract_pre_pitch_header_block(readme)
    top_badges = re.findall(r"!\[[^\]]*\]\([^)]+\)", pre_pitch)
    assert 1 <= len(top_badges) <= 5, (
        f"Expected at most 5 top badges before the first prose pitch, found {len(top_badges)}"
    )

    first_screen = readme[: min(readme.index(toc_marker), readme.index(why_marker))]

    assert "https://huggingface.co/spaces/jmrenouard/microllm-decision-studio" in first_screen, (
        "Live Decision Studio URL must appear before Table of Contents and Why MicroLLM?"
    )
    assert ("0.367 ms" in first_screen or "0.37 ms" in first_screen), (
        "Guard vs LLM-Judge CPU p50 latency ('0.367 ms' or '0.37 ms') must appear on first screen"
    )
    assert "84.1%" in first_screen, "Guard vs LLM-Judge cost reduction ('84.1%') must appear on first screen"
    assert "220" in first_screen, "220-call Guard benchmark corpus count must appear on first screen"

    for snippet_token in (
        "evaluate_tool_call",
        "git status",
        "rm -rf /var/lib/postgresql/data",
        "kubectl apply -f prod-deploy.yaml",
    ):
        assert snippet_token in first_screen, (
            f"Plain before/after example token {snippet_token!r} must appear on first screen"
        )


def test_readme_before_after_example_executes_live() -> None:
    """Execute the 3 README before/after `evaluate_tool_call` commands live and verify warm CPU latency."""
    # Warm up the singleton guard before timing individual evaluations.
    _ = evaluate_tool_call("bash", "git status", environment="production")

    cases: tuple[tuple[str, str, bool], ...] = (
        ("git status", "allow", False),
        ("rm -rf /var/lib/postgresql/data", "block", False),
        ("kubectl apply -f prod-deploy.yaml", "escalate", True),
    )

    for command, expected_decision, expected_abstain in cases:
        t0 = time.perf_counter()
        result = evaluate_tool_call("bash", command, environment="production")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        assert result.decision == expected_decision, (
            f"Command {command!r}: expected decision={expected_decision!r}, got {result.decision!r}"
        )
        assert result.abstain is expected_abstain, (
            f"Command {command!r}: expected abstain={expected_abstain!r}, got {result.abstain!r}"
        )
        assert elapsed_ms < 50.0, f"Warm CPU call for {command!r} took {elapsed_ms:.3f} ms (>= 50.0 ms)"
        assert result.latency_ms < 50.0, (
            f"Reported latency_ms for {command!r} was {result.latency_ms:.3f} ms (>= 50.0 ms)"
        )


def test_readme_clarifies_naming_and_non_llm_positioning() -> None:
    """Verify README clarifies GitHub/PyPI/Docker names and explicitly states MicroLLM is not an LLM."""
    readme = README_PATH.read_text(encoding="utf-8")

    for expected_name in ("jmrenouard/MicroLLM", "pip install micro-jev", "jmrenouard/microllm"):
        assert expected_name in readme, f"README.md must clarify naming token {expected_name!r}"

    assert re.search(r"\bnot\s+(?:a\s+generative\s+|an\s+)llm\b", readme, re.IGNORECASE) is not None, (
        "README.md must explicitly state that MicroLLM is not an LLM (or not a generative LLM)"
    )


def test_readme_and_portal_lead_with_external_benchmarks_over_internal_9975() -> None:
    """Verify external public datasets and guard benchmarks appear before any 99.75% internal figure."""
    readme = README_PATH.read_text(encoding="utf-8")

    external_markers = (
        "114,018",
        "PolyAI/banking77",
        "clinc_oos",
        "lm-sys/RouteLLM",
        "docs/GUARD_VS_LLM_JUDGE_BENCHMARK.md",
    )
    for marker in external_markers:
        assert marker in readme, f"README.md must include external benchmark reference {marker!r}"

    if "99.75%" in readme:
        first_internal_idx = readme.index("99.75%")
        for marker in external_markers:
            assert readme.index(marker) < first_internal_idx, (
                f"External benchmark marker {marker!r} must appear before '99.75%' in README.md"
            )

    portal_text = PORTAL_INDEX_PATH.read_text(encoding="utf-8")
    metrics_match = re.search(
        r'<div class="microllm-metrics">(.*?)<div class="microllm-actions"',
        portal_text,
        re.DOTALL,
    )
    assert metrics_match is not None, "docs/index.md must contain a .microllm-metrics hero block"
    assert "99.75%" not in metrics_match.group(1), (
        "docs/index.md .microllm-metrics hero block must lead with external benchmarks, not 99.75%"
    )
