# Tutorial 8: Public Dataset Intent Routing and OOS Abstention

> **Learning Goal:** Evaluate packaged offline samples from `PolyAI/banking77`, `clinc_oos` (CLINC150), and
> `lm-sys/RouteLLM` against `microllm serve` (`POST /v1/systemone` and `POST /v1/studio/analyze`), inspect
> `x_abstain` and conformal set size on out-of-scope queries, and verify zero order-flip bias (`order_flipped == False`
> and `max_probability_drift == 0.0`).

> [!WARNING]
> **Isolated Local Sandbox Only:** Run every command in this tutorial inside a temporary local directory
> (`./sandbox/public-routing-lab`) against `127.0.0.1:8000`. Never point tutorial scripts at staging or production APIs.

---

## Prerequisites

Verify these local requirements before you begin:

- Completed [Tutorial 1: Local Server Quickstart](01-local-server-quickstart.md) (`micro-jev` and `httpx` installed on
  Python `3.10+`)
- Free local TCP port `8000` on `127.0.0.1`
- Local repository checkout containing `src/microllm/data/dataset_fixtures_offline_samples.json`

---

## What You Will Build

By the end of this lesson, you will have:

1. Created an isolated `./sandbox/public-routing-lab` workspace and inspected the 8-key schema of
   `load_web_dataset_fixture(...)` across `PolyAI/banking77` (12 rows), `clinc_oos` (10 rows), and
   `lm-sys/RouteLLM` (10 rows).
2. Started `microllm serve` on `127.0.0.1:8000` in Terminal 1 and verified `/healthz`.
3. Evaluated all 32 packaged rows via `POST /v1/systemone` and `POST /v1/studio/analyze`: `12/12` Banking77 intent
   routing, `6/6` in-scope + `4/4` out-of-scope (`x_abstain=True`) on CLINC150, `10/10` RouteLLM fast-vs-deep tier
   routing, and `order_flipped=False` (`max_probability_drift=0.0`).
4. Stopped the server cleanly and removed the temporary sandbox.

```mermaid
flowchart LR
    FIX["Offline Web Fixtures (Banking77 + CLINC150 + RouteLLM)"] --> LAB["./sandbox/public-routing-lab/public_routing_lab.py"]
    LAB --> SYS1["POST /v1/systemone (Intent + Tier Routing)"]
    LAB --> STUDIO["POST /v1/studio/analyze (Conformal + Order-Flip Audit)"]
    SYS1 --> METRICS["12/12 Banking77 + 10/10 RouteLLM"]
    STUDIO --> OOS["4/4 CLINC150 OOS x_abstain=True + 0.0 Drift"]
```

---

## Step 1: Prepare Your Sandbox and Inspect the Packaged Dataset Fixtures

Create a dedicated local directory and enter it.

In **bash**:

```bash
mkdir -p ./sandbox/public-routing-lab
cd ./sandbox/public-routing-lab
```

In **PowerShell**:

```powershell
New-Item -ItemType Directory -Force -Path ./sandbox/public-routing-lab | Out-Null
Set-Location ./sandbox/public-routing-lab
```

Inspect the offline fixtures backed by `src/microllm/data/dataset_fixtures_offline_samples.json`:

```bash
python -c "from microllm import load_web_dataset_fixture; b=load_web_dataset_fixture('PolyAI/banking77'); c=load_web_dataset_fixture('clinc_oos'); r=load_web_dataset_fixture('lm-sys/RouteLLM'); print('Counts:', len(b), len(c), len(r)); print('Keys:', list(b[0].keys())); print('Banking77[0]:', b[0]['id'], b[0]['expected_result']); print('CLINC OOS:', [x['id'] for x in c if x['metadata']['is_out_of_scope']])"
```

Expected output:

```text
Counts: 12 10 10
Keys: ['id', 'domain', 'message', 'decision_type', 'instructions', 'rules', 'expected_result', 'metadata']
Banking77[0]: BANK77-0001 card_arrival
CLINC OOS: ['CLINC-0007', 'CLINC-0008', 'CLINC-0009', 'CLINC-0010']
```

Every fixture row provides the exact 8 keys: `id`, `domain`, `message`, `decision_type`, `instructions`, `rules`,
`expected_result`, and `metadata`.

---

## Step 2: Start `microllm serve` in Terminal 1

In your first terminal, start the local System-1 HTTP server on `127.0.0.1:8000`:

```bash
microllm serve --host 127.0.0.1 --port 8000
```

> [!TIP]
> If `microllm` is not on your shell `PATH`, run `python -m microllm.cli serve --host 127.0.0.1 --port 8000` inside
> your active virtual environment.

In your second terminal (inside `./sandbox/public-routing-lab`), verify `/healthz`:

```bash
curl -s http://127.0.0.1:8000/healthz
```

Expected output:

```json
{"status":"ok","service":"microllm"}
```

---

## Step 3: Run Banking77, CLINC150 OOS, and RouteLLM Evaluation

Create `./sandbox/public-routing-lab/public_routing_lab.py` to evaluate all three datasets against `POST /v1/systemone`
and `POST /v1/studio/analyze`:

```python
import httpx
from microllm import load_web_dataset_fixture

BASE_URL = "http://127.0.0.1:8000"

banking_rows = load_web_dataset_fixture("PolyAI/banking77")
clinc_rows = load_web_dataset_fixture("clinc_oos")
route_rows = load_web_dataset_fixture("lm-sys/RouteLLM")

print(
    f"Loaded fixtures: banking77={len(banking_rows)}, "
    f"clinc_oos={len(clinc_rows)}, RouteLLM={len(route_rows)}"
)
print("Row keys:", list(banking_rows[0].keys()))

with httpx.Client(base_url=BASE_URL, timeout=30.0) as client:
    # 1. Evaluate PolyAI/banking77 (12 rows)
    bank_hits = 0
    for row in banking_rows:
        resp = client.post(
            "/v1/systemone",
            json={
                "state": {"id": row["id"], "message": row["message"]},
                "multilingual_strategy": "fast",
                "questions": {
                    "intent": {
                        "type": row["decision_type"],
                        "instructions": row["instructions"],
                        "criteria": row["rules"],
                    }
                },
            },
        )
        resp.raise_for_status()
        pred = resp.json()["answers"]["intent"]["choice"]
        if pred == row["expected_result"]:
            bank_hits += 1
    print(f"Banking77 System-1 exact match: {bank_hits}/{len(banking_rows)}")

    # 2. Evaluate clinc_oos (6 in-scope + 4 out-of-scope) via /v1/studio/analyze
    in_scope_hits = 0
    in_scope_total = 0
    oos_abstained = 0
    oos_total = 0
    print("\nCLINC150 Conformal Abstention & Order-Flip Audit:")
    for row in clinc_rows:
        q_payload = {
            "intent": {
                "type": row["decision_type"],
                "instructions": row["instructions"],
                "criteria": row["rules"],
            }
        }
        analyze = client.post(
            "/v1/studio/analyze",
            json={
                "state": {"id": row["id"], "message": row["message"]},
                "run_order_flip_test": True,
                "questions": q_payload,
            },
        )
        analyze.raise_for_status()
        body = analyze.json()
        meta = body["cascade"]["intent"]["meta"]
        flip = body["order_flip_audit"]["intent"]
        assert flip["order_flipped"] is False
        assert flip["max_probability_drift"] == 0.0

        is_oos = bool(row["metadata"]["is_out_of_scope"])
        if is_oos:
            oos_total += 1
            if meta["x_abstain"]:
                oos_abstained += 1
            print(
                f"  {row['id']} [OOS] pred={meta['choice']} x_abstain={meta['x_abstain']} "
                f"conformal_set_size={len(meta['x_conformal_set'])} "
                f"order_flipped={flip['order_flipped']} drift={flip['max_probability_drift']}"
            )
        else:
            in_scope_total += 1
            if meta["choice"] == row["expected_result"]:
                in_scope_hits += 1

    print(
        f"CLINC150 in-scope match: {in_scope_hits}/{in_scope_total}, "
        f"OOS abstained: {oos_abstained}/{oos_total}"
    )

    # 3. Evaluate lm-sys/RouteLLM (10 rows) + order invariance
    route_hits = 0
    fast_count = 0
    deep_count = 0
    for row in route_rows:
        q_payload = {
            "tier": {
                "type": row["decision_type"],
                "instructions": row["instructions"],
                "criteria": row["rules"],
            }
        }
        sys1 = client.post(
            "/v1/systemone",
            json={
                "state": {"id": row["id"], "message": row["message"]},
                "multilingual_strategy": "fast",
                "questions": q_payload,
            },
        )
        sys1.raise_for_status()
        pred = sys1.json()["answers"]["tier"]["choice"]
        if pred == row["expected_result"]:
            route_hits += 1
        if pred == "fast_system1":
            fast_count += 1
        else:
            deep_count += 1

    for label, sample in (("BANK77-0001", banking_rows[0]), ("ROUTE-0001", route_rows[0])):
        st = client.post(
            "/v1/studio/analyze",
            json={
                "state": {"id": sample["id"], "message": sample["message"]},
                "run_order_flip_test": True,
                "questions": {
                    "intent": {
                        "type": sample["decision_type"],
                        "instructions": sample["instructions"],
                        "criteria": sample["rules"],
                    }
                },
            },
        ).json()
        flip = st["order_flip_audit"]["intent"]
        print(
            f"Order-flip audit {label}: forward={flip['forward_choice']} "
            f"reverse={flip['reverse_choice']} order_flipped={flip['order_flipped']} "
            f"max_probability_drift={flip['max_probability_drift']}"
        )

    print(
        f"RouteLLM exact match: {route_hits}/{len(route_rows)} "
        f"(fast_system1={fast_count}, deep_system2={deep_count})"
    )
```

Execute the script from Terminal 2:

```bash
python public_routing_lab.py
```

Expected output:

```text
Loaded fixtures: banking77=12, clinc_oos=10, RouteLLM=10
Row keys: ['id', 'domain', 'message', 'decision_type', 'instructions', 'rules', 'expected_result', 'metadata']
Banking77 System-1 exact match: 12/12

CLINC150 Conformal Abstention & Order-Flip Audit:
  CLINC-0007 [OOS] pred=transfer x_abstain=True conformal_set_size=4 order_flipped=False drift=0.0
  CLINC-0008 [OOS] pred=order_food x_abstain=True conformal_set_size=4 order_flipped=False drift=0.0
  CLINC-0009 [OOS] pred=weather x_abstain=True conformal_set_size=2 order_flipped=False drift=0.0
  CLINC-0010 [OOS] pred=weather x_abstain=True conformal_set_size=3 order_flipped=False drift=0.0
CLINC150 in-scope match: 6/6, OOS abstained: 4/4
Order-flip audit BANK77-0001: forward=card_arrival reverse=card_arrival order_flipped=False max_probability_drift=0.0
Order-flip audit ROUTE-0001: forward=fast_system1 reverse=fast_system1 order_flipped=False max_probability_drift=0.0
RouteLLM exact match: 10/10 (fast_system1=5, deep_system2=5)
```

---

## Step 4: Interpret Conformal Set Size and Order Invariance

Review what `POST /v1/studio/analyze` revealed across all three public datasets:

1. **High-cardinality Banking77 (`15` intent labels):** System-1 resolves `12/12` queries deterministically without
   label-order sensitivity (`order_flipped=False`, `max_probability_drift=0.0`).
2. **CLINC150 out-of-scope rejection (`CLINC-0007` through `CLINC-0010`):** When an utterance falls outside the 10
   supported intents, Split Conformal prediction widens `x_conformal_set` to `2`–`4` candidates and sets
   `x_abstain=True` on all `4/4` out-of-scope rows.
3. **RouteLLM cascade splitting:** Routine support queries route to `fast_system1` (`5/5`), while formal reasoning
   and consensus proofs route to `deep_system2` (`5/5`).

---

## Step 5: Stop the Server and Clean Up the Sandbox

Return to Terminal 1 and press `Ctrl+C` to stop `microllm serve`. Verify the port is closed and delete
`./sandbox/public-routing-lab` from Terminal 2.

In **bash**:

```bash
curl -sf http://127.0.0.1:8000/healthz || echo "Local server stopped cleanly."
cd ../..
rm -rf ./sandbox/public-routing-lab
```

In **PowerShell**:

```powershell
try { Invoke-RestMethod http://127.0.0.1:8000/healthz | Out-Null } catch { "Local server stopped cleanly." }
Set-Location ../..
Remove-Item -Recurse -Force ./sandbox/public-routing-lab -ErrorAction SilentlyContinue
```

Expected output:

```text
Local server stopped cleanly.
```

---

## Next Steps

- Fit custom temperature scaling and conformal quantiles on labeled datasets:
  [Calibrate Conformal Abstention](../02-how-to-guides/operations/calibrate-conformal-abstention-on-labeled-data.md)
- Review runtime environment variables, `conformal_alpha`, and model profiles:
  [Environment and Model Profiles](../03-reference/configuration/environment-and-model-profiles.md)
- Read the mathematical foundations behind Per-K calibration and set-valued order invariance:
  [Calibration and Order Invariance](../04-explanation/deep-dives/calibration-and-order-invariance.md)
