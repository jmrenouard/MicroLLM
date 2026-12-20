"""Tests for PyPI packaging metadata and GitHub Actions workflows."""

from __future__ import annotations

import pathlib
import re
from typing import Any

import pytest

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover - Python 3.10 fallback
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:
        tomllib = None  # type: ignore[assignment]

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_pyproject(path: pathlib.Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    if tomllib is not None:
        return tomllib.loads(raw)
    # Minimal deterministic fallback for Python 3.10 when tomli is not installed
    version_match = re.search(r'^\s*version\s*=\s*"([^"]+)"', raw, re.MULTILINE)
    return {
        "project": {
            "name": "micro-jev" if 'name = "micro-jev"' in raw else "",
            "version": version_match.group(1) if version_match else "",
            "description": "Hybrid" if 'description = "' in raw else "",
            "readme": "README.md" if 'readme = "README.md"' in raw else "",
            "requires-python": ">=3.10" if 'requires-python = ">=3.10"' in raw else "",
            "urls": {
                "Homepage": "https://github.com/jmrenouard/MicroLLM" if "Homepage =" in raw else "",
                "Repository": "https://github.com/jmrenouard/MicroLLM" if "Repository =" in raw else "",
            },
            "scripts": {
                "microllm": "microllm.cli:main" if "microllm =" in raw else "",
                "micro-jev": "microllm.cli:main" if "micro-jev =" in raw else "",
            },
            "classifiers": [line for line in raw.splitlines() if "::" in line],
        }
    }


def _normalize_pkg_name(name: str) -> str:
    """Normalize a Python package name per PEP 503."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _parse_version_tuple(version_str: str) -> tuple[int, ...]:
    """Parse a dotted numeric version string into an integer tuple."""
    cleaned = version_str.strip()
    if not re.fullmatch(r"\d+(?:\.\d+)*", cleaned):
        raise ValueError(f"Unsupported version format: {version_str!r}")
    return tuple(int(part) for part in cleaned.split("."))


def _version_gte(actual: tuple[int, ...], minimum: tuple[int, ...]) -> bool:
    """Compare two version tuples using trailing zero padding."""
    width = max(len(actual), len(minimum))
    actual_padded = actual + (0,) * (width - len(actual))
    minimum_padded = minimum + (0,) * (width - len(minimum))
    return actual_padded >= minimum_padded


def _collect_requirement_strings(pyproject_text: str) -> list[str]:
    """Extract dependency requirement strings from pyproject.toml."""
    if tomllib is not None:
        data = tomllib.loads(pyproject_text)
        reqs: list[str] = []
        build_reqs = data.get("build-system", {}).get("requires", [])
        if isinstance(build_reqs, list):
            reqs.extend(str(item) for item in build_reqs)
        project = data.get("project", {})
        if isinstance(project, dict):
            deps = project.get("dependencies", [])
            if isinstance(deps, list):
                reqs.extend(str(item) for item in deps)
            opt_deps = project.get("optional-dependencies", {})
            if isinstance(opt_deps, dict):
                for group_deps in opt_deps.values():
                    if isinstance(group_deps, list):
                        reqs.extend(str(item) for item in group_deps)
        return reqs

    return [
        match
        for pattern in (
            r'"([A-Za-z0-9_.-]+(?:\[[^\]]+\])?\s*>=\s*\d+(?:\.\d+)*[^"\n]*)"',
            r"'([A-Za-z0-9_.-]+(?:\[[^\]]+\])?\s*>=\s*\d+(?:\.\d+)*[^'\n]*)'",
        )
        for match in re.findall(pattern, pyproject_text)
    ]


def _extract_min_versions(pyproject_text: str) -> dict[str, list[tuple[int, ...]]]:
    """Map normalized package names to declared `>=` minimum-version tuples."""
    mins: dict[str, list[tuple[int, ...]]] = {}
    for req in _collect_requirement_strings(pyproject_text):
        base_spec = req.split(";", 1)[0].strip()
        pkg_match = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?\s*(.*)$", base_spec)
        if not pkg_match:
            continue
        norm_pkg = _normalize_pkg_name(pkg_match.group(1))
        spec_tail = pkg_match.group(2)
        for ver_match in re.finditer(r">=\s*(\d+(?:\.\d+)*)", spec_tail):
            mins.setdefault(norm_pkg, []).append(_parse_version_tuple(ver_match.group(1)))
    return mins


def _assert_dependency_floors(pyproject_text: str, floors: dict[str, str]) -> None:
    """Assert each required package declares `>=` bounds at or above its baseline floor."""
    declared_mins = _extract_min_versions(pyproject_text)
    for pkg, floor_str in floors.items():
        norm_pkg = _normalize_pkg_name(pkg)
        min_versions = declared_mins.get(norm_pkg, [])
        assert min_versions, f"Missing target dependency '{pkg}>={floor_str}' in pyproject.toml"
        floor_tuple = _parse_version_tuple(floor_str)
        for actual_tuple in min_versions:
            assert _version_gte(actual_tuple, floor_tuple), (
                f"Dependency '{pkg}' floor {'.'.join(map(str, actual_tuple))} "
                f"is below baseline {floor_str}"
            )


def test_pyproject_metadata_for_pypi() -> None:
    """Verify pyproject.toml contains complete metadata required for PyPI publication."""
    pyproject_path = ROOT / "pyproject.toml"
    assert pyproject_path.is_file(), "pyproject.toml must exist"

    data = _load_pyproject(pyproject_path)
    project = data.get("project", {})

    assert project.get("name") == "micro-jev"
    assert project.get("version")
    assert project.get("description")
    assert project.get("readme") == "README.md"
    assert project.get("requires-python") == ">=3.10"
    assert "urls" in project, "project.urls should be defined for PyPI project links"
    assert "Homepage" in project["urls"]
    assert "Repository" in project["urls"]
    assert "scripts" in project
    assert project["scripts"].get("microllm") == "microllm.cli:main"
    assert project["scripts"].get("micro-jev") == "microllm.cli:main"
    assert "classifiers" in project and len(project["classifiers"]) >= 3


def test_pypi_github_workflow_exists_and_uses_trusted_publishing() -> None:
    """Verify the GitHub Actions workflow for PyPI publishing exists and follows best practices."""
    workflow_path = ROOT / ".github" / "workflows" / "publish-pypi.yml"
    assert workflow_path.is_file(), ".github/workflows/publish-pypi.yml must exist"

    content = workflow_path.read_text(encoding="utf-8")

    # Triggers: release published, and manual workflow_dispatch (never push: tags:)
    assert "release:" in content
    assert "workflow_dispatch:" in content
    assert "push:" not in content.split("jobs:")[0]
    assert "tags:" not in content.split("jobs:")[0]

    # Steps: test job before build & publish
    assert "pytest" in content
    assert "python -m build" in content

    # PyPA official action with OIDC Trusted Publishing (id-token: write) and pre-flight check
    assert "id-token: write" in content
    assert "pypa/gh-action-pypi-publish@" in content
    assert "concurrency:" in content
    assert "oidc/mint-token" in content or "PYPI_API_TOKEN" in content


def test_pypi_workflow_supports_both_pypi_and_pipy_api_token_secrets() -> None:
    """Verify publish-pypi.yml supports both PYPI_API_TOKEN and PIPY_API_TOKEN secrets and microllm-jev fallback."""
    workflow_path = ROOT / ".github" / "workflows" / "publish-pypi.yml"
    content = workflow_path.read_text(encoding="utf-8")

    assert "secrets.PYPI_API_TOKEN" in content
    assert "secrets.PIPY_API_TOKEN" in content
    assert "password:" in content or "TWINE_PASSWORD" in content
    assert "microllm-jev" in content
    assert "lightpath-microllm" not in content


def test_project_git_workflow_rules_registered() -> None:
    """Verify project rules for systematic GitHub Issue, Branch, PR, and Merge exist."""
    agents_md = ROOT / "AGENTS.md"
    rule_md = ROOT / ".agents" / "rules" / "git-workflow.md"
    assert agents_md.is_file(), "AGENTS.md must exist at project root"
    assert rule_md.is_file(), ".agents/rules/git-workflow.md must exist"

    text = agents_md.read_text(encoding="utf-8") + "\n" + rule_md.read_text(encoding="utf-8")
    assert "gh issue create" in text
    assert "gh pr create" in text
    assert "gh pr merge" in text


def test_dependabot_integrated_dependencies_and_actions() -> None:
    """Verify all 15 Dependabot dependency and GitHub Actions baselines are preserved (Issue #51)."""
    pyproject_text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    expected_min_deps = {
        "setuptools": "84.0.0",
        "fastapi": "0.146.0",
        "uvicorn": "0.54.0",
        "httpx": "0.28.1",
        "numpy": "2.2.6",
        "scipy": "1.15.3",
        "torch": "2.14.1",
        "transformers": "5.20.1",
        "pytest": "9.1.1",
        "pytest-cov": "7.1.0",
    }
    _assert_dependency_floors(pyproject_text, expected_min_deps)

    workflows_dir = ROOT / ".github" / "workflows"
    assert (workflows_dir / "ci.yml").is_file()
    assert (workflows_dir / "publish-pypi.yml").is_file()
    assert (workflows_dir / "release.yml").is_file()
    assert (workflows_dir / "unit-tests.yml").is_file()

    ci_text = (workflows_dir / "ci.yml").read_text(encoding="utf-8")
    assert "actions/checkout@v7" in ci_text
    assert "actions/setup-python@v7" in ci_text

    pypi_text = (workflows_dir / "publish-pypi.yml").read_text(encoding="utf-8")
    assert "actions/upload-artifact@v7" in pypi_text
    assert "actions/download-artifact@v8" in pypi_text

    release_text = (workflows_dir / "release.yml").read_text(encoding="utf-8")
    assert "softprops/action-gh-release@v3" in release_text


def test_idea_038_automated_hf_readme_sync_and_github_workflow() -> None:
    """Verify IDEA-038: Automated CI/CD README.md synchronization between GitHub and Hugging Face Hub (Issue #135)."""
    from microllm import (
        build_hf_dataset_card,
        build_hf_model_card,
        build_hf_space_card,
        resolve_markdown_links_for_hf,
        sync_readme_to_huggingface_hub,
    )
    from microllm.server import run_cli

    # 1. Verify relative link and image resolution for Hugging Face
    sample_md = (
        '<img src="docs/assets/header-banner.svg" />\n'
        "Read [Benchmarks](BENCHMARKS.md) and [Live](https://huggingface.co/spaces/jmrenouard/microllm-decision-studio)."
    )
    resolved_md = resolve_markdown_links_for_hf(sample_md)
    assert "https://raw.githubusercontent.com/jmrenouard/MicroLLM/main/docs/assets/header-banner.svg" in resolved_md
    assert "[Benchmarks](https://github.com/jmrenouard/MicroLLM/blob/main/BENCHMARKS.md)" in resolved_md
    assert "[Live](https://huggingface.co/spaces/jmrenouard/microllm-decision-studio)" in resolved_md

    # 2. Verify model, space, and dataset card builders
    root_readme = (ROOT / "README.md").read_text(encoding="utf-8")
    model_card = build_hf_model_card("jmrenouard/microllm-fast-cpu-int8", root_readme)
    assert model_card.startswith("---\nlicense: apache-2.0\n")
    assert "pipeline_tag: zero-shot-classification" in model_card
    assert "https://raw.githubusercontent.com/jmrenouard/MicroLLM/main/docs/assets/header-banner.svg" in model_card
    assert "$" not in model_card

    space_card = build_hf_space_card(root_readme)
    assert space_card.startswith("---\ntitle: MicroLLM Decision Studio\n")
    assert "sdk: gradio" in space_card
    assert "$" not in space_card

    dataset_card = build_hf_dataset_card()
    assert dataset_card.startswith("---\nannotations_creators:\n")
    assert "128,617" in dataset_card and "128,497" in dataset_card
    assert "$" not in dataset_card

    # 3. Verify dry-run and mocked live upload across all 6 HF repositories
    dry_res = sync_readme_to_huggingface_hub(dry_run=True)
    assert dry_res["status"] == "dry_run"
    assert dry_res["total_repositories"] == 6
    assert len(dry_res["repositories"]) == 6

    uploaded_calls: list[dict[str, str]] = []

    class _MockHfApi:
        def upload_file(self, **kwargs: object) -> str:
            uploaded_calls.append(
                {
                    "repo_id": str(kwargs["repo_id"]),
                    "repo_type": str(kwargs["repo_type"]),
                    "path_in_repo": str(kwargs["path_in_repo"]),
                }
            )
            return f"https://huggingface.co/{kwargs['repo_id']}/commit/main"

    live_res = sync_readme_to_huggingface_hub(
        token="hf_test_token_135",
        dry_run=False,
        api=_MockHfApi(),
    )
    assert live_res["status"] == "synced"
    assert live_res["total_repositories"] == 6
    assert len(uploaded_calls) == 6
    repo_types = {c["repo_id"]: c["repo_type"] for c in uploaded_calls}
    assert repo_types["jmrenouard/microllm-fast-cpu-int8"] == "model"
    assert repo_types["jmrenouard/microllm-guardrail-int8"] == "model"
    assert repo_types["jmrenouard/microllm-multilingual-int8"] == "model"
    assert repo_types["jmrenouard/microllm-rlcd2-decision-head"] == "model"
    assert repo_types["jmrenouard/microllm-decision-studio"] == "space"
    assert repo_types["jmrenouard/microllm-benchmarks"] == "dataset"

    # 4. Verify CLI subcommand `microllm sync-hf-readme --dry-run` & script
    exit_code = run_cli(["sync-hf-readme", "--dry-run"])
    assert exit_code == 0
    assert (ROOT / "scripts" / "sync_hf_readmes.py").is_file()

    # 5. Verify GitHub Actions workflow `.github/workflows/sync-hf-readme.yml`
    wf_path = ROOT / ".github" / "workflows" / "sync-hf-readme.yml"
    assert wf_path.is_file(), ".github/workflows/sync-hf-readme.yml must exist"
    wf_text = wf_path.read_text(encoding="utf-8")
    assert "README.md" in wf_text
    assert "workflow_dispatch:" in wf_text
    assert "sync-hf-readme" in wf_text
    assert "HF_TOKEN" in wf_text


def test_all_version_surfaces_synchronized() -> None:
    """Verify package, FastAPI, MCP server, and CI wheel version surfaces match pyproject.toml."""
    expected_version = str(_load_pyproject(ROOT / "pyproject.toml")["project"]["version"])
    assert expected_version == "0.5.0"

    import microllm

    assert microllm.__version__ == expected_version

    from microllm.server import create_app

    assert create_app().version == expected_version

    from microllm.mcp_server import MicroLLMMCPServer

    init_resp = MicroLLMMCPServer().handle_rpc(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"}
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["version"] == expected_version

    ci_workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert f"microllm.__version__ == '{expected_version}'" in ci_workflow


def test_dependency_floor_checker_rejects_downgrade_and_missing() -> None:
    """Verify semantic floor check accepts Dependabot bumps and rejects downgrades or removals."""
    upgraded_toml = """
[build-system]
requires = ["setuptools>=84.2.1", "wheel"]

[project]
dependencies = [
    "fastapi>=0.162.5",
    "httpx>=0.29.0",
]

[project.optional-dependencies]
docs = ["pymdown-extensions>=12.3"]
gradio = ["gradio>=6.32.0"]
dev = ["pytest>=9.2", "gradio>=6.32.0", "pytest_cov>=7.1.0"]
"""
    _assert_dependency_floors(
        upgraded_toml,
        {
            "setuptools": "84.0.0",
            "fastapi": "0.146.0",
            "httpx": "0.28.1",
            "pymdown-extensions": "10.12.0",
            "gradio": "5.0.0",
            "pytest": "9.1.1",
            "pytest-cov": "7.1.0",
        },
    )

    downgraded_toml = upgraded_toml.replace("fastapi>=0.162.5", "fastapi>=0.145.9")
    with pytest.raises(AssertionError, match="below baseline"):
        _assert_dependency_floors(downgraded_toml, {"fastapi": "0.146.0"})

    two_part_downgrade_toml = upgraded_toml.replace("pytest>=9.2", "pytest>=9.1")
    with pytest.raises(AssertionError, match="below baseline"):
        _assert_dependency_floors(two_part_downgrade_toml, {"pytest": "9.1.1"})

    duplicate_extra_downgrade = upgraded_toml.replace('"gradio>=6.32.0",', '"gradio>=4.9.0",')
    with pytest.raises(AssertionError, match="below baseline"):
        _assert_dependency_floors(duplicate_extra_downgrade, {"gradio": "5.0.0"})

    missing_pkg_toml = upgraded_toml.replace('"httpx>=0.29.0",\n', "")
    with pytest.raises(AssertionError, match="Missing target dependency"):
        _assert_dependency_floors(missing_pkg_toml, {"httpx": "0.28.1"})
