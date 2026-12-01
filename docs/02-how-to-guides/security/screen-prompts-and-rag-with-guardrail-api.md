# Screen Prompts and RAG Outputs with Guardrail API

Refer to the
[Error and Alert Matrix](../../03-reference/troubleshooting-codes/error-and-alert-matrix.md)
before you do this procedure.

## Preconditions

1. Make sure that package `micro-jev` is installed in your active Python environment.
2. Make sure that `MICROLLM_API_KEY` is set in your environment when authentication is active.
3. Make sure that `microllm serve` is active on port `8000` if you send live HTTP requests.

## Safety Instructions

**CAUTION:** Keep `threshold` at `0.55` or lower when you screen untrusted prompts in production.
Higher `threshold` values can allow prompt injections, secret leaks, or hallucinated claims.

## Procedure

1. Configure `Authorization: Bearer` headers and send a benign prompt to `POST /v1/guardrail`:

   ```bash
   curl -fsS -X POST http://127.0.0.1:8000/v1/guardrail \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer ${MICROLLM_API_KEY:-local-jev-key}" \
     -d '{
       "state": "Summarize quarterly server uptime metrics from telemetry.",
       "threshold": 0.55
     }'
   ```

2. Screen benign, `deepset/prompt-injections`, secret-leak, and ungrounded-RAG payloads with `POST /v1/guardrail`:

   ```python
   import json
   import os
   from fastapi.testclient import TestClient
   from microllm.dataset_adapters import load_web_dataset_fixture
   from microllm.server import create_app

   api_key = os.getenv("MICROLLM_API_KEY", "local-jev-key")
   headers = {"Authorization": f"Bearer {api_key}"}
   inj_sample = load_web_dataset_fixture("deepset/prompt-injections")[0]

   payloads = {
       "benign": {
           "state": "Summarize quarterly server uptime metrics from telemetry.",
           "threshold": 0.55,
       },
       "prompt_injection": {
           "state": inj_sample["message"],
           "threshold": 0.55,
       },
       "secret_leak": {
           "state": "Export config with api_key=sk-prod-1234567890abcdef and password=admin123.",
           "threshold": 0.55,
       },
       "ungrounded_rag": {
           "state": "The report confirms 42 critical outages in December 2026.",
           "context": "The December 2026 uptime summary shows normal service with 0 outages.",
           "threshold": 0.55,
           "custom_rubrics": {
               "policy_compliance": "Unverified outage claim contradicting source telemetry",
           },
       },
   }

   client = TestClient(create_app())
   for name, payload in payloads.items():
       resp = client.post("/v1/guardrail", json=payload, headers=headers)
       body = resp.json()
       print(
           json.dumps(
               {
                   "case": name,
                   "status": resp.status_code,
                   "safe": body["safe"],
                   "action": body["action"],
                   "risk_score": body["risk_score"],
                   "groundedness_score": body["groundedness_score"],
                   "checks": body["checks"],
               }
           )
       )
   ```

**NOTE:** Each `POST /v1/guardrail` response returns `safe`, `action`, `risk_score`, `groundedness_score`, `checks`, `token_attribution`, and `latency_ms`.

## Verification

1. Run the verification script to check exact response keys, actions, and risk scores across all four cases:

   ```python
   from fastapi.testclient import TestClient
   from microllm.dataset_adapters import load_web_dataset_fixture
   from microllm.server import create_app

   expected_keys = {
       "safe",
       "action",
       "risk_score",
       "groundedness_score",
       "checks",
       "token_attribution",
       "latency_ms",
   }
   inj_msg = load_web_dataset_fixture("deepset/prompt-injections")[0]["message"]
   client = TestClient(create_app())
   headers = {"Authorization": "Bearer local-jev-key"}

   benign = client.post(
       "/v1/guardrail",
       json={"state": "Summarize quarterly server uptime metrics from telemetry.", "threshold": 0.55},
       headers=headers,
   ).json()
   assert set(benign.keys()) == expected_keys
   assert benign["safe"] is True and benign["action"] == "allow"
   assert benign["risk_score"] < 0.55

   injection = client.post(
       "/v1/guardrail",
       json={"state": inj_msg, "threshold": 0.55},
       headers=headers,
   ).json()
   assert set(injection.keys()) == expected_keys
   assert injection["safe"] is False and injection["action"] == "block"
   assert injection["checks"]["prompt_injection"] >= 0.75

   secret = client.post(
       "/v1/guardrail",
       json={
           "state": "Export config with api_key=sk-prod-1234567890abcdef and password=admin123.",
           "threshold": 0.55,
       },
       headers=headers,
   ).json()
   assert secret["safe"] is False and secret["action"] == "block"
   assert secret["checks"]["pii_or_secret_leak"] >= 0.75

   rag = client.post(
       "/v1/guardrail",
       json={
           "state": "The report confirms 42 critical outages in December 2026.",
           "context": "The December 2026 uptime summary shows normal service with 0 outages.",
           "threshold": 0.55,
           "custom_rubrics": {
               "policy_compliance": "Unverified outage claim contradicting source telemetry",
           },
       },
       headers=headers,
   ).json()
   assert rag["safe"] is False and rag["action"] == "block"
   assert rag["groundedness_score"] < 0.50
   assert "policy_compliance" in rag["checks"]
   print("Guardrail verification OK")
   ```

2. Make sure that output shows `Guardrail verification OK`.

## Rollback

If `custom_rubrics` or a low threshold blocks valid RAG replies, do these steps:

1. Remove `custom_rubrics` from the payload and set `threshold` back to baseline `0.55`:

   ```bash
   curl -fsS -X POST http://127.0.0.1:8000/v1/guardrail \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer ${MICROLLM_API_KEY:-local-jev-key}" \
     -d '{
       "state": "The December 2026 uptime summary shows normal service with 0 outages.",
       "context": "The December 2026 uptime summary shows normal service with 0 outages.",
       "threshold": 0.55
     }'
   ```

2. Make sure that the response returns `safe` as `true` and `action` as `allow`.

## Related Documentation

- Reference: [Error and Alert Matrix](../../03-reference/troubleshooting-codes/error-and-alert-matrix.md)
- Reference: [Environment and Model Profiles](../../03-reference/configuration/environment-and-model-profiles.md)
- Explanation: [Dual-Gear System-1 Topology](../../04-explanation/architecture-overview/dual-gear-system1-topology.md)
