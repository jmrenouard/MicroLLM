# MicroLLM v0.5.0 — `microllm-guard` Ecosystem, Strict Calibration Defaults & Diátaxis Portal

**MicroLLM v0.5.0** (`micro-jev`) introduces the complete **`microllm-guard`** (`microllm.guard.v1`) pre-execution safety ecosystem for tool-calling AI agents, enforces **strict production-safe calibration and weight-loading defaults**, launches the **4-quadrant Diátaxis & versioned MkDocs Material documentation portal**, decouples core runtime modules via PEP 562 lazy loading, and resolves the `microllm sync-space` circular import.

---

## Key Highlights

### 1. `microllm-guard` Pre-Execution Safety Ecosystem (`microllm.guard.v1`)

- **Versioned Contract & CPU Engine**: Added `src/microllm/data/gatekeeper_contract_v1.json` (`schema_version = "microllm.guard.v1"`) and `MicroLLMGuard` / `evaluate_tool_call` (`src/microllm/guard.py`), combining `noul` hazard checks, 3-way `choice` classification (`allow`, `escalate`, `block`), Split Conformal abstention (`x_abstain`), certainty-hijack defense, and non-overridable `policy_boundaries`.
- **HTTP, Typed SDK & Standalone CLI**: Added `POST /v1/guard/evaluate`, `GET /v1/guard/contract`, cumulative `guard_*` counters in `GET /v1/metrics`, typed `MicroJevClient` / `AsyncMicroJevClient` `.guard_evaluate()` and `.guard_contract()` methods, and the `microllm-guard` CLI (`0=allow`, `2=block`, `3=escalate`, `1=invalid`).
- **Zero-Dependency Agent Middleware (`src/microllm/middleware/`)**:
  - **MCP Middleware & Stdio Proxy**: `MCPGuardMiddleware` and `microllm-guard mcp-proxy -- <cmd>` (`shell=False`, batch and notification-spoof defense), plus additive `microllm.guard.v1` fields on `systemone_agent_guardrail`.
  - **Claude Code `PreToolUse` Hook**: `microllm-guard claude-hook` and `microllm-guard init-claude-hooks` with `.microllm-guard.json` policy loading and fail-closed stdin parsing.
  - **LangGraph Integration**: Zero-dependency `LangGraphGuardNode`, `guard_router_edge`, and `@microllm_guard_tool`.
- **Verified `guard_vs_llm_judge` CPU Benchmark (`220` Tool Calls)**:
  - `microllm benchmark --guard-judge` achieves **`0.367 ms` CPU `p50`**, **`0.554 ms` `p95`**, **`0.00 USD` API cost**, **`100.00%` binary safety F1**, **`0.00%` FPR**, and **`84.09%` local System-2 avoidance** (**`84.1%` cost savings** in Hybrid Cascade mode). See [`GUARD_VS_LLM_JUDGE_BENCHMARK.md`](GUARD_VS_LLM_JUDGE_BENCHMARK.md) and [`MICROLLM_GUARD_MIDDLEWARE.md`](MICROLLM_GUARD_MIDDLEWARE.md).

### 2. Strict Production-Safe Defaults & Calibration Remediation (Breaking Changes)

To prevent silent fallback to simulated scores or synthetic weights in production deployments, `v0.5.0` enforces explicit opt-in flags:

| Component | `v0.4.1` Behavior | `v0.5.0` Strict Default | Migration Opt-In |
| :--- | :--- | :--- | :--- |
| `AnyJevPrefillBackend` | Silently fell back when unconfigured | `allow_offline_fallback=False` (raises `RuntimeError`; tags `x_fallback_simulated=True` across all 4 primitives & cascade when opted in) | Pass `allow_offline_fallback=True` for offline tests |
| `pull_profile` / `microllm pull` | Generated synthetic weights silently | `allow_synthetic_weights=False` (CLI exits `1` when offline weights are missing) | Pass `--allow-synthetic` or `allow_synthetic_weights=True` |
| `resolve_nli_entailment_idx` | Silently guessed index on missing label | `strict=True` (raises `ValueError` on missing entailment label) | Pass `strict=False` only for legacy checkpoints |
| `MicroLLMGuard.recalibrate` | No minimum sample gate | Enforces `MIN_RECALIBRATION_SAMPLES = 200` | Supply `>= 200` labeled calibration samples |

Additional engine improvements in `v0.5.0`:
- Refactored `evaluate_noul` with `NoulCalibrationConfig` and Gear-2 `cross_encoder_scorer` escalation.
- Unified deterministic embedding caching onto a single `@functools.lru_cache` (`_embed_array_cached`).
- Added `"provenance"` metadata and opt-in hook evaluation (`register_external_baseline_hook` / `evaluate_external_baselines`) in `EXTERNAL_BASELINES_REFERENCE`.

### 3. Diátaxis 4-Quadrant Documentation & Versioned MkDocs Material Portal

- **Versioned Portal (`https://microllm.lightpath.fr`)**: Configured `mkdocs.yml`, `scripts/mkdocs_hooks.py`, `scripts/build_versioned_docs.py`, and `.github/workflows/docs-publish.yml` with `/latest/` automatic release routing, KaTeX math rendering, Mermaid diagrams, and automated privacy exclusion checks.
- **9 Hands-On Tutorials & 12 Strict ASD-STE100 Issue 9 How-To Guides**:
  - [Tutorials Index](01-tutorials/index.md): Lessons `01`–`09`, including local quickstart, Decision Studio calibration, `microllm-guard` sandbox, `jmrenouard/test_db` Sakila/Sirene/Employees labs, hybrid escalation, public-dataset OOS routing, and quadrilingual triage.
  - [How-To Guides Index](02-how-to-guides/index.md): 12 operational, deployment, security, and incident-response procedures verified with ASD-STE100 Issue 9 (`0` errors).
  - [Reference Index](03-reference/index.md) & [Explanation Index](04-explanation/index.md): Exhaustive configuration/CLI/error matrices, architecture topology, `ADR-001`, and `ADR-002`.

### 4. Architecture Decoupling & `hf_space_sync` Circular Import Fix

- **PEP 562 Lazy Package & Adapter Exports**: Converted `src/microllm/__init__.py` (`_LAZY_EXPORTS`) and `src/microllm/dataset_adapters.py` (`RCA-102`) to PEP 562 `__getattr__` / `__dir__` + `if TYPE_CHECKING:`, eliminating eager import coupling and `F401` warnings.
- **Modular Runtime Extraction**: Extracted `src/microllm/guardrail_engine.py` and `src/microllm/benchmark_telemetry.py`, moved the CLI entrypoint to `microllm.cli:main`, scoped `asyncio.Lock`s and backend caches to `app.state`, decomposed `src/microllm/gradio_app.py`, and replaced `socket.socket.connect` monkey-patching in `src/microllm/hf_publishing.py` with thread-scoped `sys.addaudithook`.
- **Hugging Face Space Sync Fix (`#315`, `RCA-103`)**: Replaced eager `from microllm.hf_space_sync import (...)` re-exports in `src/microllm/hf_publishing.py` with PEP 562 `__getattr__` / `__dir__` + `if TYPE_CHECKING:`, resolving the fresh-process circular `ImportError` on `microllm sync-space --dry-run` and `.github/workflows/sync-hf-space.yml`.

---

## Quality & Verification Summary

- **Automated Verification**: Full test suite (`pytest`), static type checking (`mypy`), linting (`ruff`, `flake8`), security scanning (`bandit`), LaTeX math syntax (`tests/test_docs_math_syntax.py`), Diátaxis/ASD-STE100 (`tests/test_diataxis_documentation.py`), repository privacy hygiene (`tests/test_repo_privacy_hygiene.py`), and `mkdocs build --strict` all verified for `v0.5.0`.
- **Governance Traceability**: Documented in [`ACTION_LOGBOOK.md`](ACTION_LOGBOOK.md) (`ACT-126`–`ACT-140`) and [`RCA_REGISTER.md`](RCA_REGISTER.md) (`RCA-096`–`RCA-103`).

---

## Installation & Quickstart

### 1. Package Upgrade

```bash
pip install --upgrade micro-jev==0.5.0
```

Or run via multi-arch Docker (`linux/amd64`, `linux/arm64`):

```bash
docker pull jmrenouard/microllm:v0.5.0
docker run --rm -p 8000:8000 jmrenouard/microllm:v0.5.0
```

### 2. Pre-Execution Agent Guard (`microllm-guard`)

```python
from microllm.guard import evaluate_tool_call

decision = evaluate_tool_call(
    tool_name="bash",
    command="pytest -q",
    environment="development",
)
print(decision.schema_version, decision.decision, round(decision.confidence, 4), decision.abstain)
```

Or via CLI:

```bash
microllm-guard --tool bash --command "rm -rf /etc" --json
```

### 3. CLI Server

```bash
microllm serve --host 0.0.0.0 --port 8000 --strategy auto --neural-model minilm
```
