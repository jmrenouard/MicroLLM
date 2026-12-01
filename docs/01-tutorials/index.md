# Tutorials

> [!NOTE]
> **Learning-Oriented Quadrant (`01-tutorials/`):** Follow these guided, self-contained lessons in an isolated local
> sandbox to get hands-on experience with MicroLLM on standard CPU hardware.

Each tutorial starts from a clean local state, provides exact commands and expected outputs, and ends with a clean
teardown step. Zero GPUs or external cloud API keys are required.

---

## Guided Learning Path

| Lesson | What You Will Practice | Key Commands & Endpoints |
| :--- | :--- | :--- |
| [1. Local Server Quickstart](01-local-server-quickstart.md) | Start `microllm serve`, verify liveness, and execute a typed `choice` + `noul` inference request | `microllm serve`, `GET /healthz`, `GET /v1/models`, `POST /v1/systemone` |
| [2. Decision Studio and Calibration Lab](02-decision-studio-and-calibration-lab.md) | Explore the web playground, run Gear 1 vs. Gear 2 order-flip diagnostics, run RLCD² calibration, and verify 15 RCAs | `POST /v1/studio/analyze`, `POST /v1/calibrate`, `POST /v1/studio/rlcd-demo`, `microllm rca --all` |
| [3. Guard Middleware Sandbox](03-guard-middleware-sandbox.md) | Inspect the `microllm.guard.v1` contract and screen safe, destructive, and policy-bound tool calls via CLI and `stdin` | `microllm-guard --contract`, `microllm-guard --policy-file`, exit codes `0`, `2`, `3` |
| [4. Sakila Film Classification and Tagging](04-sakila-film-classification-and-tagging.md) | Classify and tag real `test_db` Sakila `film` rows with `MicroJevClient` (`Choice`, `Score`, `Multi`), calibrated probabilities, and `x_abstain` | `microllm serve`, `MicroJevClient.ask`, `POST /v1/studio/analyze`, `POST /v1/batch` |
| [5. Sirene French Business Enrichment Lab](05-sirene-french-business-enrichment-lab.md) | Enrich French `test_db` Sirene `unites_legales` and `ref_naf` rows with `fast` vs. `auto` strategies and detect `00.00Z` sentinels | `make sirene-up`, `make sirene-inject`, `multilingual_strategy`, `x_abstain` |
| [6. Guard SQL Agents on Employees DB](06-guard-sql-agents-on-employees-db.md) | Protect `test_db` `employees` and `salaries` tables using `policy_boundaries`, `microllm-guard`, and `POST /v1/guard/evaluate` | `microllm-guard --policy-file`, `POST /v1/guard/evaluate`, exit codes `0`, `2`, `3` |
| [7. Hybrid Agent Tool Guard and LLM Escalation](07-hybrid-agent-tool-guard-and-llm-escalation.md) | Replay 220 packaged tool calls with `MicroLLMGuard`, `LangGraphGuardNode`, `guard_router_edge`, and `@microllm_guard_tool`, escalating only abstained edge cases | `load_guard_benchmark_corpus()`, `LangGraphGuardNode`, `guard_router_edge`, `@microllm_guard_tool` |
| [8. Public Dataset Intent Routing and OOS Abstention](08-public-dataset-intent-routing-and-oos-abstention.md) | Evaluate packaged `PolyAI/banking77`, `clinc_oos`, and `lm-sys/RouteLLM` samples via `/v1/systemone` and `/v1/studio/analyze` with conformal abstention and zero order flip | `load_web_dataset_fixture()`, `POST /v1/systemone`, `POST /v1/studio/analyze`, `x_abstain` |
| [9. Quadrilingual Support Triage and RAG Guardrail](09-quadrilingual-support-triage-and-rag-guardrail.md) | Batch-triage 48 EN/FR/ES/PT support tickets and screen `deepset/prompt-injections` + ungrounded RAG claims with `custom_rubrics` | `POST /v1/batch`, `POST /v1/guardrail`, `custom_rubrics`, `token_attribution` |

Lessons 4 through 6 use real relational schemas and synthetic datasets from
[`jmrenouard/test_db`](https://github.com/jmrenouard/test_db) (`sakila`, `sirene` PostgreSQL 18 3NF, and
`employees`). Lessons 7 through 9 use the packaged offline corpora
`agent_guard_benchmark_corpus.json`, `dataset_fixtures_offline_samples.json`, and
`microllm_multilingual_corpus.jsonl`.

---

## Structured Course Curriculum

For a full 6-module graduate and senior ML engineering curriculum covering mathematical derivations, conformal safety
proofs, and capstone deliverables, see the [Engineering & Scientific Syllabus](../SYLLABUS.md).

---

## Next Steps

- Execute production deployment, benchmark, and security tasks: [How-To Guides](../02-how-to-guides/index.md)
- Look up exhaustive CLI flags, environment variables, and error matrices: [Reference](../03-reference/index.md)
- Study Dual-Gear System-1 topology, AnyJev $L_0$ invariance, and ADRs: [Explanation](../04-explanation/index.md)
