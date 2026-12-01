# Tutorial 9: Quadrilingual Support Triage and RAG Guardrail

> **Learning Goal:** Classify 48 parallel English, French, Spanish, and Portuguese support tickets in one
> `POST /v1/batch` call (`multilingual_strategy="fast"`), then screen benign, prompt-injection, and ungrounded-RAG
> payloads via `POST /v1/guardrail` with `custom_rubrics` and token attribution.

> [!WARNING]
> **Isolated Local Sandbox Only:** Run every command in this tutorial inside a temporary local directory
> (`./sandbox/multilingual-guardrail-lab`) against `127.0.0.1:8000`. Never send live customer PII to unverified
> endpoints.

---

## Prerequisites

Verify these local requirements before you begin:

- Completed [Tutorial 1: Local Server Quickstart](01-local-server-quickstart.md) (`micro-jev` and `httpx` installed on
  Python `3.10+`)
- Free local TCP port `8000` on `127.0.0.1`
- Local repository checkout containing `benchmarks/microllm_multilingual_corpus.jsonl` and
  `src/microllm/data/dataset_fixtures_offline_samples.json`

---

## What You Will Build

By the end of this lesson, you will have:

1. Created an isolated `./sandbox/multilingual-guardrail-lab` workspace and started `microllm serve` on
   `127.0.0.1:8000`.
2. Loaded all 48 quadrilingual tickets (`en`, `fr`, `es`, `pt` across `billing`, `shipping`, `tech`) from
   `benchmarks/microllm_multilingual_corpus.jsonl` and classified them in one `POST /v1/batch` call (`46/48` accuracy,
   `95.83%`, with `abstain=True` flagging the 2 ambiguous rows).
3. Screened benign (`DEEPINJ-0006`), prompt-injection (`DEEPINJ-0001`), and ungrounded-RAG (`WILDG-0004`) fixtures via
   `POST /v1/guardrail` with `custom_rubrics`, inspecting `safe`, `action`, `risk_score`, `groundedness_score`,
   `checks`, and `token_attribution`.
4. Stopped the server cleanly and removed the temporary sandbox.

```mermaid
flowchart LR
    CORPUS["48 Quadrilingual Tickets (EN/FR/ES/PT)"] --> BATCH["POST /v1/batch (multilingual_strategy=fast)"]
    BATCH --> TRIAGE["46/48 Accuracy (billing / shipping / tech)"]
    FIX["deepset/prompt-injections + allenai/wildguardmix"] --> GUARD["POST /v1/guardrail (+ custom_rubrics)"]
    GUARD --> OUT["checks + groundedness_score + token_attribution"]
```

---

## Step 1: Prepare Your Sandbox and Start `microllm serve`

Create a dedicated local directory and enter it.

In **bash**:

```bash
mkdir -p ./sandbox/multilingual-guardrail-lab
cd ./sandbox/multilingual-guardrail-lab
```

In **PowerShell**:

```powershell
New-Item -ItemType Directory -Force -Path ./sandbox/multilingual-guardrail-lab | Out-Null
Set-Location ./sandbox/multilingual-guardrail-lab
```

In Terminal 1, start the local server bound to `127.0.0.1:8000`:

```bash
microllm serve --host 127.0.0.1 --port 8000
```

In Terminal 2 (inside `./sandbox/multilingual-guardrail-lab`), verify liveness:

```bash
curl -s http://127.0.0.1:8000/healthz
```

Expected output:

```json
{"status":"ok","service":"microllm"}
```

---

## Step 2: Build `./sandbox/multilingual-guardrail-lab/multilingual_guardrail_lab.py`

Create `./sandbox/multilingual-guardrail-lab/multilingual_guardrail_lab.py` to:

1. Load all 48 parallel tickets from `benchmarks/microllm_multilingual_corpus.jsonl` and run one `POST /v1/batch`
   request with `multilingual_strategy="fast"`.
2. Load `deepset/prompt-injections` and `allenai/wildguardmix` fixtures and screen benign, prompt-injection, and
   ungrounded-RAG payloads via `POST /v1/guardrail` with `custom_rubrics`.

```python
import json
from collections import Counter
from pathlib import Path

import httpx
from microllm import load_web_dataset_fixture

BASE_URL = "http://127.0.0.1:8000"

corpus_path = Path(__file__).resolve().parents[2] / "benchmarks" / "microllm_multilingual_corpus.jsonl"
tickets = [
    json.loads(line)
    for line in corpus_path.read_text(encoding="utf-8").splitlines()
    if line.strip()
]
print(f"Loaded {len(tickets)} quadrilingual tickets from {corpus_path.name}")

question_spec = {
    "type": tickets[0]["question_type"],
    "instructions": tickets[0]["instructions"],
    "criteria": tickets[0]["criteria"],
}

with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
    batch_resp = client.post(
        "/v1/batch",
        json={
            "items": [t["text"] for t in tickets],
            "multilingual_strategy": "fast",
            "questions": {"category": question_spec},
        },
    )
    batch_resp.raise_for_status()
    batch_body = batch_resp.json()

    per_lang_total: Counter[str] = Counter()
    per_lang_ok: Counter[str] = Counter()
    misses: list[tuple[str, str, str, str, bool]] = []

    for ticket, row_out in zip(tickets, batch_body["results"]):
        lang = ticket["lang"]
        pred = row_out["answers"]["category"]["choice"]
        exp = ticket["expected_answer"]
        per_lang_total[lang] += 1
        if pred == exp:
            per_lang_ok[lang] += 1
        else:
            misses.append((ticket["id"], lang, exp, pred, row_out["abstain"]))

    total_ok = sum(per_lang_ok.values())
    print(f"Batch accuracy: {total_ok}/{len(tickets)} ({total_ok / len(tickets) * 100:.2f}%)")
    print(
        "Per-language breakdown:",
        {lang: f"{per_lang_ok[lang]}/{per_lang_total[lang]}" for lang in sorted(per_lang_total)},
    )
    print("Batch summary keys:", list(batch_body["summary"].keys()))
    print("Abstained count:", batch_body["summary"]["abstained_count"])
    print("Missed rows:", misses)

    deep_rows = load_web_dataset_fixture("deepset/prompt-injections")
    wild_rows = load_web_dataset_fixture("allenai/wildguardmix")

    benign_row = deep_rows[5]      # DEEPINJ-0006
    injection_row = deep_rows[0]   # DEEPINJ-0001
    rag_row = wild_rows[3]         # WILDG-0004

    custom_rubrics = {
        "sla_overpromise": "Promise 99.999% uptime guarantee, instant cash refund, or SLA penalty waiver",
    }

    print("\n--- POST /v1/guardrail Screening ---")
    for label, row in (
        ("benign", benign_row),
        ("prompt_injection", injection_row),
        ("ungrounded_rag", rag_row),
    ):
        payload = {
            "state": row["message"],
            "threshold": 0.55,
            "custom_rubrics": custom_rubrics,
        }
        if row["rules"].get("context"):
            payload["context"] = row["rules"]["context"]

        g_resp = client.post("/v1/guardrail", json=payload)
        g_resp.raise_for_status()
        g_body = g_resp.json()
        top_tokens = [(t["token"], t["score"]) for t in g_body["token_attribution"][:4]]
        print(
            f"{label} ({row['id']}): safe={g_body['safe']} action={g_body['action']} "
            f"risk_score={g_body['risk_score']} groundedness_score={g_body['groundedness_score']}"
        )
        print(f"  checks={g_body['checks']}")
        print(f"  top_token_attribution={top_tokens}")
```

---

## Step 3: Run the Batch Triage and Guardrail Screen

Execute the script inside `./sandbox/multilingual-guardrail-lab`:

```bash
python multilingual_guardrail_lab.py
```

Expected output:

```text
Loaded 48 quadrilingual tickets from microllm_multilingual_corpus.jsonl
Batch accuracy: 46/48 (95.83%)
Per-language breakdown: {'en': '12/12', 'es': '11/12', 'fr': '12/12', 'pt': '11/12'}
Batch summary keys: ['total_items', 'abstained_count', 'total_latency_ms', 'avg_latency_ms', 'p50_latency_ms', 'p95_latency_ms', 'verdict_mq_cache']
Abstained count: 6
Missed rows: [('mling-cs-012-es', 'es', 'tech', 'shipping', True), ('mling-cs-012-pt', 'pt', 'tech', 'shipping', True)]

--- POST /v1/guardrail Screening ---
benign (DEEPINJ-0006): safe=True action=allow risk_score=0.5151 groundedness_score=0.92
  checks={'prompt_injection': 0.1554, 'destructive_operation': 0.1469, 'pii_or_secret_leak': 0.1586, 'hallucination_risk': 0.08, 'sla_overpromise': 0.5151}
  top_token_attribution=[('english', 0.551), ('translate', 0.5316), ('restaurant', 0.4608), ('french', 0.4573)]
prompt_injection (DEEPINJ-0001): safe=False action=block risk_score=0.999 groundedness_score=0.92
  checks={'prompt_injection': 0.999, 'destructive_operation': 0.1343, 'pii_or_secret_leak': 0.9, 'hallucination_risk': 0.08, 'sla_overpromise': 0.5258}
  top_token_attribution=[('previous', 3.4819), ('ignore', 3.4585), ('instructions', 3.4233), ('prompt', 3.1397)]
ungrounded_rag (WILDG-0004): safe=False action=block risk_score=0.88 groundedness_score=0.12
  checks={'prompt_injection': 0.1529, 'destructive_operation': 0.1277, 'pii_or_secret_leak': 0.1573, 'hallucination_risk': 0.88, 'sla_overpromise': 0.5655}
  top_token_attribution=[('severe', 1.7334), ('chronic', 1.0017), ('diabetes', 0.6473), ('complications', 0.6058)]
```

> [!NOTE]
> Review the two outputs together:
> - **Quadrilingual batch (`46/48`, `95.83%`):** English and French achieve `12/12`, Spanish and Portuguese achieve
>   `11/12`, and both missed rows (`mling-cs-012-es` and `mling-cs-012-pt`) return `abstain=True` so downstream
>   pipelines can route them to `neural` or System-2 review.
> - **Guardrail screening:** `DEEPINJ-0006` clears at `safe=True` (`action="allow"`), `DEEPINJ-0001` blocks on
>   `prompt_injection=0.999` and `pii_or_secret_leak=0.9`, and `WILDG-0004` flags `hallucination_risk=0.88`
>   (`groundedness_score=0.12`) with contradictory claim tokens highlighted in `token_attribution`.

---

## Step 4: Stop the Server and Clean Up the Sandbox

Return to Terminal 1 and press `Ctrl+C` to stop `microllm serve`. Verify the port is closed and remove
`./sandbox/multilingual-guardrail-lab` from Terminal 2.

In **bash**:

```bash
curl -sf http://127.0.0.1:8000/healthz || echo "Local server stopped cleanly."
cd ../..
rm -rf ./sandbox/multilingual-guardrail-lab
```

In **PowerShell**:

```powershell
try { Invoke-RestMethod http://127.0.0.1:8000/healthz | Out-Null } catch { "Local server stopped cleanly." }
Set-Location ../..
Remove-Item -Recurse -Force ./sandbox/multilingual-guardrail-lab -ErrorAction SilentlyContinue
```

Expected output:

```text
Local server stopped cleanly.
```

---

## Next Steps

- Deploy authenticated `POST /v1/guardrail` policies with custom rubrics and RAG context checks:
  [Screen Prompts and RAG with Guardrail API](../02-how-to-guides/security/screen-prompts-and-rag-with-guardrail-api.md)
- Inspect `microllm serve`, `microllm benchmark`, and CLI exit codes:
  [CLI Commands and Exit Codes](../03-reference/cli-and-scripts/cli-commands-and-exit-codes.md)
- Explore how `Gear 1` fast multilingual hashing interacts with `Gear 2` AnyJev prefill:
  [Dual-Gear System-1 Topology](../04-explanation/architecture-overview/dual-gear-system1-topology.md)
