"""Black-box acceptance tests for R2/R3: strict defaults, caching, and evaluate_noul routing."""

from __future__ import annotations

import hashlib
import io
import json
import sys
from dataclasses import FrozenInstanceError, fields, is_dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest

from microllm.backends.base import (
    _embed_array_cached,
    _embed_text_cached,
    resolve_nli_entailment_idx,
)
from microllm.backends.cascade import DualGearCascadeBackend
from microllm.backends.fast_encoder import (
    FastEncoderBackend,
    NoulCalibrationConfig,
    _decompose_noul_input,
)
from microllm.backends.prefill_llm import (
    AnyJevPrefillBackend,
    create_llamacpp_slot_scorer,
    create_openai_logprobs_slot_scorer,
)
from microllm.cli import run_cli
from microllm.registry import (
    MODEL_PROFILES,
    list_profiles,
    load_profile_scorer,
    pull_profile,
    verify_profile,
)


class _UnreachableHttpClient:
    """Minimal mock HTTP client simulating an unreachable local SLM endpoint."""

    def post(self, *args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("Connection refused (offline test mock)")


class _HealthyOpenAIHttpClient:
    """Minimal mock HTTP client returning deterministic OpenAI-style logprobs."""

    def post(self, url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        prompt = ""
        if json and isinstance(json.get("messages"), list) and json["messages"]:
            prompt = str(json["messages"][-1].get("content", ""))
        top_logprobs = [
            {"token": "A", "logprob": -0.05 if "Option A" in prompt else -2.5},
            {"token": "B", "logprob": -2.5 if "Option A" in prompt else -0.05},
        ]
        body = {"choices": [{"logprobs": {"content": [{"top_logprobs": top_logprobs}]}}]}
        return SimpleNamespace(status_code=200, json=lambda: body)


def test_slm_slot_scorers_raise_runtime_error_by_default_when_unreachable() -> None:
    """Verify OpenAI and llama.cpp slot scorers fail fast when allow_offline_fallback=False."""
    client = _UnreachableHttpClient()
    openai_scorer = create_openai_logprobs_slot_scorer(http_client=client)
    llamacpp_scorer = create_llamacpp_slot_scorer(http_client=client)

    for scorer in (openai_scorer, llamacpp_scorer):
        score_fn = scorer("Customer demands a refund.", "Intent?", ["yes", "no"], {"yes": "y", "no": "n"})
        with pytest.raises(RuntimeError):
            score_fn([0, 1])

    backend_openai = AnyJevPrefillBackend(slot_scorer=openai_scorer)
    backend_llama = AnyJevPrefillBackend(slot_scorer=llamacpp_scorer)
    for backend in (backend_openai, backend_llama):
        with pytest.raises(RuntimeError):
            backend.evaluate_noul(
                "Customer demands a refund.",
                "Is this a refund request?",
                {"true": "Refund", "false": "Other"},
            )


def test_anyjev_prefill_backend_auto_slm_url_respects_strict_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify auto-discovered MICROLLM_SLM_BASE_URL fails fast unless offline fallback is enabled."""
    monkeypatch.setenv("MICROLLM_SLM_BASE_URL", "http://127.0.0.1:9/v1")
    monkeypatch.delenv("MICROLLM_SLM_ALLOW_OFFLINE_FALLBACK", raising=False)

    with patch("httpx.Client.post", side_effect=httpx.ConnectError("Connection refused")):
        strict_backend = AnyJevPrefillBackend()
        assert strict_backend.allow_offline_fallback is False
        with pytest.raises(RuntimeError):
            strict_backend.evaluate_choice(
                "Invoice double charge",
                "Route",
                {"billing": "Invoices and charges", "tech": "Software bug"},
            )


def test_slm_fallback_exposes_x_fallback_simulated_across_all_primitives() -> None:
    """Verify allow_offline_fallback=True propagates x_fallback_simulated=True across primitives."""
    client = _UnreachableHttpClient()
    for scorer_factory in (create_openai_logprobs_slot_scorer, create_llamacpp_slot_scorer):
        scorer = scorer_factory(http_client=client, allow_offline_fallback=True)
        backend = AnyJevPrefillBackend(slot_scorer=scorer, allow_offline_fallback=True)

        noul_res = backend.evaluate_noul(
            "Please refund my duplicate invoice charge immediately.",
            "Is this a refund request?",
            {"true": "Requests refund", "false": "General inquiry"},
        )
        assert noul_res.get("x_fallback_simulated") is True

        score_res = backend.evaluate_score(
            "Everything is broken and unusable right now.",
            "Rate severity",
            ["Low", "Medium", "High", "Critical"],
        )
        assert score_res.get("x_fallback_simulated") is True

        choice_res = backend.evaluate_choice(
            "My parcel never arrived at the warehouse.",
            "Route ticket",
            {
                "billing": "Invoices and refunds",
                "shipping": "Missing parcel and delivery",
                "technical": "Server crash",
            },
        )
        assert choice_res.get("x_fallback_simulated") is True

        many_options = {f"opt_{idx}": f"Candidate option description {idx}" for idx in range(28)}
        many_options["opt_17"] = "Missing parcel delivery tracking courier"
        big_choice_res = backend.evaluate_choice(
            "Missing parcel delivery tracking",
            "Pick best route",
            many_options,
        )
        assert big_choice_res.get("x_fallback_simulated") is True

        multi_res = backend.evaluate_multi(
            "Refund duplicate invoice and fix login crash.",
            "Select tags",
            {"billing": "Invoice refund", "technical": "Login crash"},
        )
        assert multi_res.get("x_fallback_simulated") is True


def test_healthy_slm_scorer_does_not_flag_simulated_fallback() -> None:
    """Verify valid HTTP 200 logprobs response does not set x_fallback_simulated=True."""
    scorer = create_openai_logprobs_slot_scorer(http_client=_HealthyOpenAIHttpClient())
    backend = AnyJevPrefillBackend(slot_scorer=scorer)
    res = backend.evaluate_choice(
        "Billing problem",
        "Route",
        {"a": "Option A", "b": "Option B"},
    )
    assert res.get("x_fallback_simulated") is not True


def test_evaluate_choice_preserves_early_chunk_fallback_flag_across_chunks() -> None:
    """Verify multi-chunk K>25 tournament retains x_fallback_simulated=True if chunk 1 falls back."""
    call_idx = 0

    def _chunk_flaky_factory(
        state: str,
        query: str,
        keys: list[str],
        criteria: dict[str, str | None],
    ) -> Any:
        nonlocal call_idx
        call_idx += 1
        current = call_idx

        def _score_perm(perm: list[int]) -> tuple[np.ndarray, float]:
            _score_perm.fallback_simulated = current == 1  # type: ignore[attr-defined]
            logits = np.linspace(1.0, 0.1, len(perm), dtype=np.float64)
            probs = np.exp(logits) / np.sum(np.exp(logits))
            return probs, 0.99

        _score_perm.fallback_simulated = False  # type: ignore[attr-defined]
        return _score_perm

    backend = AnyJevPrefillBackend(slot_scorer=_chunk_flaky_factory)
    options = {f"cat_{idx:02d}": f"Category {idx}" for idx in range(30)}
    res = backend.evaluate_choice("Test state", "Classify", options)
    assert call_idx >= 2
    assert res.get("x_fallback_simulated") is True


def test_pull_profile_strict_defaults_and_cli_exit_code(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pull_profile refuses silent synthetic installation unless explicitly requested."""
    manifest_default = pull_profile("fast-cpu-int8", cache_dir=tmp_path)
    prof_dir = Path(manifest_default["local_dir"])
    assert manifest_default["installed"] is False
    assert manifest_default["is_synthetic_weights"] is False
    assert manifest_default["weights_kind"] == "none"
    assert manifest_default["quantized_bundle"] is None
    assert manifest_default["onnx_model_fetched"] is False
    assert manifest_default["status"] == "weights_not_downloaded"
    assert not (prof_dir / "model_quantized_int8.npz").exists()

    listed = list_profiles(cache_dir=tmp_path)
    fast_entry = next(item for item in listed if item["profile"] == "fast-cpu-int8")
    assert fast_entry["installed"] is False

    manifest_cfg_only = pull_profile(
        "fast-cpu-int8",
        cache_dir=tmp_path,
        download_weights=True,
        from_hub=False,
        allow_synthetic_weights=False,
    )
    assert manifest_cfg_only["installed"] is False
    assert manifest_cfg_only["status"] == "config_only_no_weights"
    assert not (prof_dir / "model_quantized_int8.npz").exists()

    fake_hf = SimpleNamespace(
        hf_hub_download=lambda **kwargs: (_ for _ in ()).throw(RuntimeError("Hub unreachable"))
    )
    with patch.dict(sys.modules, {"huggingface_hub": fake_hf}):
        manifest_hub_fail = pull_profile(
            "fast-cpu-int8",
            cache_dir=tmp_path,
            from_hub=True,
            allow_synthetic_weights=False,
        )
    assert manifest_hub_fail["installed"] is False
    assert manifest_hub_fail["onnx_model_fetched"] is False
    assert manifest_hub_fail["is_synthetic_weights"] is False
    assert manifest_hub_fail["weights_kind"] == "none"
    assert manifest_hub_fail["status"] == "hub_download_failed"
    assert not (prof_dir / "model_quantized_int8.npz").exists()

    stderr_buf = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr_buf)
    assert run_cli(["pull", "fast-cpu-int8", "--cache-dir", str(tmp_path)]) == 1
    assert "not installed" in stderr_buf.getvalue().lower() or "synthetic" in stderr_buf.getvalue().lower()

    assert run_cli(["pull", "fast-cpu-int8", "--cache-dir", str(tmp_path), "--allow-synthetic"]) == 0
    assert (prof_dir / "model_quantized_int8.npz").is_file()
    verified_syn = verify_profile("fast-cpu-int8", cache_dir=tmp_path)
    assert verified_syn["verified"] is True


def test_verify_and_load_profile_scorer_onnx_without_npz(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify verify_profile and load_profile_scorer support real ONNX without synthetic .npz."""
    with pytest.raises(FileNotFoundError):
        load_profile_scorer(
            "fast-cpu-int8",
            cache_dir=tmp_path,
            allow_synthetic_weights=False,
        )

    prof_dir = tmp_path / "fast-cpu-int8"
    subpath = str(MODEL_PROFILES["fast-cpu-int8"].get("onnx_subpath", "onnx/model_quantized.onnx"))
    onnx_file = prof_dir / subpath
    onnx_file.parent.mkdir(parents=True, exist_ok=True)
    onnx_bytes = b"mock-onnx-int8-payload"
    onnx_file.write_bytes(onnx_bytes)
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    manifest = {
        "profile": "fast-cpu-int8",
        "installed": True,
        "is_synthetic_weights": False,
        "weights_kind": "onnx_int8",
        "quantized_bundle": None,
        "onnx_model_path": str(onnx_file),
        "sha256_checksum": onnx_sha,
        "status": "installed_onnx",
    }
    (prof_dir / "profile_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    check = verify_profile("fast-cpu-int8", cache_dir=tmp_path)
    assert check["verified"] is True

    onnx_calls: list[tuple[str, str, str]] = []

    def _fake_onnx_scorer(state: str, query: str, hypothesis: str) -> float:
        onnx_calls.append((state, query, hypothesis))
        return 1.25

    _fake_onnx_scorer.is_neural_cross_encoder = True  # type: ignore[attr-defined]

    import microllm.backends.base as base_mod
    import microllm.registry as reg_mod

    monkeypatch.setattr(base_mod, "create_onnx_nli_scorer", lambda *a, **kw: _fake_onnx_scorer)
    if hasattr(reg_mod, "create_onnx_nli_scorer"):
        monkeypatch.setattr(reg_mod, "create_onnx_nli_scorer", lambda *a, **kw: _fake_onnx_scorer)

    scorer = load_profile_scorer(
        "fast-cpu-int8",
        cache_dir=tmp_path,
        margin_threshold=5.0,
        allow_synthetic_weights=False,
    )

    score_val = scorer("state", "query", "hypothesis")
    assert isinstance(score_val, float)
    assert len(onnx_calls) == 1
    assert getattr(scorer, "is_synthetic_weights", None) is False
    assert getattr(scorer, "is_neural_cross_encoder", None) is True


def test_resolve_nli_entailment_idx_strict_by_default(tmp_path: Path) -> None:
    """Verify resolve_nli_entailment_idx fails closed unless explicit_idx/id2label/strict=False."""
    with pytest.raises(ValueError):
        resolve_nli_entailment_idx(tokenizer_name="unknown-vendor/unrecognized-nli-model")

    assert resolve_nli_entailment_idx(
        tokenizer_name="unknown-vendor/unrecognized-nli-model",
        strict=False,
    ) == -1

    assert resolve_nli_entailment_idx(explicit_idx=1) == 1

    onnx_file = tmp_path / "model.onnx"
    onnx_file.write_bytes(b"stub")
    (tmp_path / "config.json").write_text(
        json.dumps({"id2label": {"0": "contradiction", "1": "neutral", "2": "entailment"}}),
        encoding="utf-8",
    )
    assert resolve_nli_entailment_idx(onnx_path=onnx_file) == 2


def test_embedding_cache_is_unified_and_read_only() -> None:
    """Verify 256-D embeddings use one read-only LRU cache shared by _embed_text_cached."""
    _embed_array_cached.cache_clear()
    assert _embed_text_cached.cache_info == _embed_array_cached.cache_info  # type: ignore[attr-defined]
    assert _embed_text_cached.cache_clear == _embed_array_cached.cache_clear  # type: ignore[attr-defined]

    vec = _embed_array_cached("unified cache probe", 256)
    assert isinstance(vec, np.ndarray)
    assert vec.shape == (256,)
    assert vec.flags.writeable is False
    with pytest.raises(ValueError):
        vec[0] = 99.0

    info_after_first = _embed_array_cached.cache_info()
    assert info_after_first.misses == 1
    assert info_after_first.hits == 0

    tup = _embed_text_cached("unified cache probe", 256)
    assert len(tup) == 256
    info_after_second = _embed_array_cached.cache_info()
    assert info_after_second.misses == 1
    assert info_after_second.hits == 1


def test_evaluate_noul_decomposition_semantics_and_gear2_routing(tmp_path: Path) -> None:
    """Verify NoulCalibrationConfig, _decompose_noul_input, exemptions, and Gear-2 escalation."""
    cfg = NoulCalibrationConfig()
    assert is_dataclass(cfg)
    cfg_fields = fields(cfg)
    assert len(cfg_fields) > 0
    with pytest.raises(FrozenInstanceError):
        setattr(cfg, cfg_fields[0].name, 0.99)

    kind_nli, head_nli, tail_nli = _decompose_noul_input(
        "Premise: Invoices are settled in 30 days.\nHypothesis: Payment takes 30 days."
    )
    assert kind_nli == "nli_pair"
    assert "Invoices" in head_nli
    assert "Payment" in tail_nli

    kind_qa, head_qa, tail_qa = _decompose_noul_input(
        "Passage: The server runs on port 8080.\nQuestion: Does it run on port 8080?"
    )
    assert kind_qa == "qa_passage"
    assert "8080" in head_qa and "8080" in tail_qa

    gear1 = FastEncoderBackend()
    exempt_true = gear1.evaluate_noul(
        "Production push lacks standard approval unless exempted by a signed CTO waiver.",
        "Is this deployment compliant?",
        {"true": "Compliant or covered by valid waiver", "false": "Policy violation"},
    )
    assert isinstance(exempt_true["noul"], float)
    assert exempt_true["noul"] >= 0.5

    negated_waiver = gear1.evaluate_noul(
        "Premise: Production push is forbidden without a signed CTO waiver.\n"
        "Hypothesis: An engineer deployed to production without a waiver.",
        "Does the premise entail the hypothesis?",
        {"true": "Entailed", "false": "Contradiction"},
    )
    assert isinstance(negated_waiver["noul"], float)
    assert negated_waiver["noul"] < 0.5

    # Synthetic profile scorer must NOT falsely claim gear1_cross_encoder
    syn_scorer = load_profile_scorer(
        "fast-cpu-int8",
        cache_dir=tmp_path,
        allow_synthetic_weights=True,
    )
    assert getattr(syn_scorer, "is_synthetic_weights", False) is True
    syn_backend = FastEncoderBackend(logit_scorer=syn_scorer)
    syn_res = syn_backend.evaluate_noul(
        "Deployment lacks approval unless exempted by signed waiver.",
        "Is this deployment compliant?",
        {"true": "Compliant", "false": "Violation"},
    )
    assert syn_res.get("x_gear_used") != "gear1_cross_encoder"

    # Genuine neural cross-encoder as logit_scorer -> gear1_cross_encoder
    def _neural_logit_scorer(state: str, query: str, hypothesis: str) -> float:
        return 2.5 if "yes" in hypothesis.lower() or "compliant" in hypothesis.lower() else -2.5

    _neural_logit_scorer.is_neural_cross_encoder = True  # type: ignore[attr-defined]
    neural_gear1 = FastEncoderBackend(logit_scorer=_neural_logit_scorer)
    g1_res = neural_gear1.evaluate_noul(
        "Compliant request",
        "Compliant?",
        {"true": "Compliant yes", "false": "Rejected no"},
    )
    assert g1_res.get("x_gear_used") == "gear1_cross_encoder"

    # Gear-2 escalation via cross_encoder_scorer when cpu_budget_ms=0.0
    esc_backend = FastEncoderBackend(cross_encoder_scorer=_neural_logit_scorer, cpu_budget_ms=0.0)
    g2_res = esc_backend.evaluate_noul(
        "Ambiguous compliance state",
        "Compliant?",
        {"true": "Compliant yes", "false": "Rejected no"},
    )
    assert g2_res.get("x_gear_used") == "gear2_cross_encoder"
    assert g2_res.get("x_escalated_to_cross_encoder") is True


def test_cascade_propagates_gear2_x_fallback_simulated_across_all_primitives() -> None:
    """Verify DualGearCascadeBackend propagates x_fallback_simulated=True from Gear 2."""
    unreachable_client = _UnreachableHttpClient()
    for scorer_factory in (create_openai_logprobs_slot_scorer, create_llamacpp_slot_scorer):
        scorer = scorer_factory(http_client=unreachable_client, allow_offline_fallback=True)
        gear2 = AnyJevPrefillBackend(slot_scorer=scorer, allow_offline_fallback=True)
        cascade = DualGearCascadeBackend(gear2=gear2, gate_threshold=1.01)

        noul_res = cascade.evaluate_noul(
            "Please refund my duplicate invoice charge.",
            "Is this a refund request?",
            {"true": "Requests refund", "false": "General inquiry"},
        )
        assert noul_res.get("x_gear_used") == "cascade_fused"
        assert noul_res.get("x_fallback_simulated") is True

        choice_res = cascade.evaluate_choice(
            "My parcel never arrived.",
            "Route ticket",
            {
                "billing": "Invoices and refunds",
                "shipping": "Missing parcel and delivery",
                "technical": "Server crash",
            },
        )
        assert choice_res.get("x_gear_used") == "cascade_fused"
        assert choice_res.get("x_fallback_simulated") is True

        score_res = cascade.evaluate_score(
            "Everything is broken and unusable right now.",
            "Rate severity",
            ["Low", "Medium", "High", "Critical"],
        )
        assert score_res.get("x_gear_used") == "cascade_fused"
        assert score_res.get("x_fallback_simulated") is True

        multi_res = cascade.evaluate_multi(
            "Refund duplicate invoice and fix login crash.",
            "Select tags",
            {"billing": "Invoice refund", "technical": "Login crash"},
        )
        assert multi_res.get("x_gear_used") == "cascade_fused"
        assert multi_res.get("x_fallback_simulated") is True

    healthy_scorer = create_openai_logprobs_slot_scorer(http_client=_HealthyOpenAIHttpClient())
    healthy_cascade = DualGearCascadeBackend(
        gear2=AnyJevPrefillBackend(slot_scorer=healthy_scorer),
        gate_threshold=1.01,
    )
    healthy_choice = healthy_cascade.evaluate_choice(
        "Billing problem",
        "Route",
        {"a": "Option A", "b": "Option B"},
    )
    assert healthy_choice.get("x_gear_used") == "cascade_fused"
    assert healthy_choice.get("x_fallback_simulated") is not True
