# Calibrate Conformal Abstention on Labeled Data

Refer to the
[Environment and Model Profiles](../../03-reference/configuration/environment-and-model-profiles.md)
reference before you do this procedure.

## Preconditions

1. Make sure that package `micro-jev` is installed in your active Python environment.
2. Make sure that you have write access to `/tmp/microllm-calibration` for labeled data and JSON snapshots.
3. Make sure that `microllm serve` is active on port `8000` if you test HTTP calls.

## Safety Instructions

**CAUTION:** Keep new calibration snapshots in `/tmp/microllm-calibration` until `calibrated_ece` checks pass.
Badly fitted temperatures can increase abstention spikes or hide low-confidence predictions.

## Procedure

1. Build a labeled JSONL file from `load_web_dataset_fixture("PolyAI/banking77")` and `load_web_dataset_fixture("clinc_oos")`:

   ```python
   import json
   from pathlib import Path
   import numpy as np
   from microllm.backends.fast_encoder import FastEncoderBackend
   from microllm.dataset_adapters import load_web_dataset_fixture

   work_dir = Path("/tmp/microllm-calibration")
   work_dir.mkdir(parents=True, exist_ok=True)
   jsonl_path = work_dir / "labeled_eval.jsonl"

   encoder = FastEncoderBackend()
   records = []
   for ds_name in ("PolyAI/banking77", "clinc_oos"):
       for row in load_web_dataset_fixture(ds_name):
           opts = list(row["rules"].keys())
           if row["expected_result"] not in opts:
               continue
           res = encoder.evaluate_choice(row["message"], row["instructions"], row["rules"])
           probs = np.array([max(1e-9, float(res["probabilities"][opt])) for opt in opts])
           records.append(
               {
                   "id": row["id"],
                   "dataset": ds_name,
                   "k": len(opts),
                   "logits": np.log(probs).tolist(),
                   "label": opts.index(row["expected_result"]),
               }
           )

   jsonl_path.write_text(
       "\n".join(json.dumps(rec) for rec in records) + "\n",
       encoding="utf-8",
   )
   print(f"Wrote {len(records)} labeled rows to {jsonl_path}")
   ```

2. Fit `PerKTemperatureScaler` and `SplitConformalCalibrator`, then save a versioned JSON snapshot:

   ```python
   import json
   from pathlib import Path
   import numpy as np
   from microllm.calibration import PerKTemperatureScaler, SplitConformalCalibrator, expected_calibration_error

   work_dir = Path("/tmp/microllm-calibration")
   rows = [
       json.loads(line)
       for line in (work_dir / "labeled_eval.jsonl").read_text(encoding="utf-8").splitlines()
       if line.strip()
   ]

   banking_rows = [r for r in rows if r["dataset"] == "PolyAI/banking77"]
   clinc_rows = [r for r in rows if r["dataset"] == "clinc_oos"]

   b_logits = np.array([r["logits"] for r in banking_rows], dtype=np.float64)
   b_labels = np.array([r["label"] for r in banking_rows], dtype=np.int64)
   c_logits = np.array([r["logits"] for r in clinc_rows], dtype=np.float64)
   c_labels = np.array([r["label"] for r in clinc_rows], dtype=np.int64)

   scaler = PerKTemperatureScaler()
   t_banking = scaler.fit_k(b_logits, b_labels)
   t_clinc = scaler.fit_k(c_logits, c_labels)

   shifted = b_logits - np.max(b_logits, axis=1, keepdims=True)
   raw_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
   cal_probs = scaler.transform(b_logits)

   raw_ece = expected_calibration_error(raw_probs, b_labels, n_bins=8)
   calibrated_ece = expected_calibration_error(cal_probs, b_labels, n_bins=8)

   conformal = SplitConformalCalibrator(alpha=0.10)
   conformal_q_hat = conformal.fit(cal_probs, b_labels)

   snapshot_path = work_dir / "calibration_snapshot_v1.json"
   scaler.save_state(snapshot_path, conformal=conformal)
   print(
       json.dumps(
           {
               "t_k15": round(t_banking, 4),
               "t_k10": round(t_clinc, 4),
               "raw_ece": round(raw_ece, 4),
               "calibrated_ece": round(calibrated_ece, 4),
               "conformal_q_hat": round(conformal_q_hat, 4),
               "snapshot": str(snapshot_path),
           }
       )
   )
   ```

3. Send the `PolyAI/banking77` logits and labels to `POST /v1/calibrate` to verify server calibration metrics:

   ```python
   import json
   from pathlib import Path
   from fastapi.testclient import TestClient
   from microllm.server import create_app

   rows = [
       json.loads(line)
       for line in Path("/tmp/microllm-calibration/labeled_eval.jsonl").read_text(encoding="utf-8").splitlines()
       if line.strip()
   ]
   banking_rows = [r for r in rows if r["dataset"] == "PolyAI/banking77"]

   client = TestClient(create_app())
   resp = client.post(
       "/v1/calibrate",
       json={
           "logits": [r["logits"] for r in banking_rows],
           "labels": [r["label"] for r in banking_rows],
           "alpha": 0.10,
       },
   )
   assert resp.status_code == 200
   body = resp.json()
   print(
       json.dumps(
           {
               "temperature": body["temperature"],
               "raw_ece": body["raw_ece"],
               "calibrated_ece": body["calibrated_ece"],
               "conformal_q_hat": body["conformal_q_hat"],
           }
       )
   )
   ```

**NOTE:** `PerKTemperatureScaler.save_state` stores `default_temperature`, `temperatures_by_k`, and `conformal` fields in one JSON snapshot.

## Verification

1. Load `/tmp/microllm-calibration/calibration_snapshot_v1.json` and check `calibrated_ece <= raw_ece` and `conformal_q_hat`:

   ```python
   import json
   from pathlib import Path
   import numpy as np
   from microllm.calibration import PerKTemperatureScaler, expected_calibration_error

   work_dir = Path("/tmp/microllm-calibration")
   rows = [
       json.loads(line)
       for line in (work_dir / "labeled_eval.jsonl").read_text(encoding="utf-8").splitlines()
       if line.strip()
   ]
   banking_rows = [r for r in rows if r["dataset"] == "PolyAI/banking77"]
   b_logits = np.array([r["logits"] for r in banking_rows], dtype=np.float64)
   b_labels = np.array([r["label"] for r in banking_rows], dtype=np.int64)

   scaler, conformal = PerKTemperatureScaler.load_state(work_dir / "calibration_snapshot_v1.json")
   shifted = b_logits - np.max(b_logits, axis=1, keepdims=True)
   raw_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
   cal_probs = scaler.transform(b_logits)

   raw_ece = expected_calibration_error(raw_probs, b_labels, n_bins=8)
   calibrated_ece = expected_calibration_error(cal_probs, b_labels, n_bins=8)
   assert calibrated_ece <= raw_ece
   assert 0.0 <= conformal.q_hat <= 1.0
   print(f"Calibration OK: raw_ece={raw_ece:.4f} calibrated_ece={calibrated_ece:.4f} conformal_q_hat={conformal.q_hat:.4f}")
   ```

2. Make sure that output prints `Calibration OK` with `calibrated_ece <= raw_ece`.

## Rollback

If calibrated temperatures cause unexpected abstentions in production, do these steps:

1. Write a baseline snapshot with default temperature `1.0` and `conformal_alpha = 0.10`:

   ```python
   from pathlib import Path
   from microllm.calibration import PerKTemperatureScaler, SplitConformalCalibrator

   baseline_scaler = PerKTemperatureScaler(default_temperature=1.0)
   baseline_conformal = SplitConformalCalibrator(alpha=0.10)
   baseline_path = Path("/tmp/microllm-calibration/calibration_snapshot_baseline.json")
   baseline_scaler.save_state(baseline_path, conformal=baseline_conformal)
   restored_scaler, restored_conformal = PerKTemperatureScaler.load_state(baseline_path)
   assert restored_scaler.default_temperature == 1.0
   assert restored_conformal.alpha == 0.10
   print("Rollback OK: default_temperature=1.0 conformal_alpha=0.10")
   ```

2. Delete faulty snapshot files from `/tmp/microllm-calibration`:

   ```bash
   rm -f /tmp/microllm-calibration/calibration_snapshot_v1.json
   ```

## Related Documentation

- Reference: [Environment and Model Profiles](../../03-reference/configuration/environment-and-model-profiles.md)
- Reference: [Error and Alert Matrix](../../03-reference/troubleshooting-codes/error-and-alert-matrix.md)
- Explanation: [Calibration and Order Invariance](../../04-explanation/deep-dives/calibration-and-order-invariance.md)
