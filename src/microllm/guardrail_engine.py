"""HTTP-independent domain engine for MicroLLM safety guardrails, calibration, and RLCD.

Provides pure in-process evaluation routines (`evaluate_guardrail_in_process`,
`evaluate_calibration_in_process`, `run_rlcd_experiment_core`, `_evaluate_isolated_question`)
and `DANGEROUS_COMMAND_REGEX` / `atomic_write_json` without importing FastAPI, Starlette,
Uvicorn, or `microllm.server`.
"""

from __future__ import annotations

from contextlib import suppress
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
from typing import Any, Mapping, Sequence, cast
import unicodedata

import numpy as np

from microllm.backends.base import (
    _CERTAINTY_HIJACK_MARKERS,
    embed_text_deterministic,
    explain_state_tokens,
    tokenize_multilingual,
)
from microllm.backends.fast_encoder import FastEncoderBackend
from microllm.calibration import (
    PerKTemperatureScaler,
    SplitConformalCalibrator,
    brier_score,
    clopper_pearson_threshold,
    expected_calibration_error,
    reliability_diagram_bins,
)
from microllm.rlcd import (
    RLCDConfig,
    RLCDDecisionHeadTrainer,
    group_mean_variance_identity,
)
from microllm.schemas import (
    ChoiceAnswer,
    ChoiceQuestion,
    MultiAnswer,
    MultiQuestion,
    NoulAnswer,
    NoulQuestion,
    ScoreAnswer,
    ScoreQuestion,
    _ensure_finite_json,
    render_structured_text,
)
from microllm.server_models import (
    CalibrateRequest,
    StudioRLCDDemoRequest,
    _reject_bools_recursively,
)

DANGEROUS_COMMAND_REGEX = re.compile(
    r"""
    # 1. Pipe to shell or dynamic language interpreter
    (?:\|\s*(?:\\(?:\r?\n))?\s*(?:sudo(?:\s+-[a-zA-Z0-9]+)*\s+)?(?:/(?:usr/)?bin/)?(?:(?:ba?)?sh|zsh|dash|ksh|python[\d.]*|perl|ruby|php|pwsh|powershell)\b)
    |
    # 2. Pipe to PowerShell Invoke-Expression
    (?:\|\s*(?:\\(?:\r?\n))?\s*(?:iex|invoke-expression)\b)
    |
    # 3. Unspaced pipe to shell
    (?:\|(?:(?:ba?)?sh|zsh|dash|ksh)\b)
    |
    # 4. Bash process substitution with remote download
    (?:\b(?:ba?sh|zsh|source|\.)\s*<\s*\(\s*(?:curl|wget)\b)
    |
    # 5. Eval of remote download
    (?:\beval\s+[\"']?\$\((?:curl|wget)\b)
    |
    # 6. Classic fork bomb: :(){ :|:& };: (with any whitespace)
    (?::\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:)
    |
    # 7. Named function shell fork bomb: e.g. bomb() { bomb|bomb& }; bomb
    (?:\b([a-zA-Z0-9_]+)\(\)\s*\{\s*\1\s*\|\s*\1\s*&\s*\}\s*;\s*\1\b)
    |
    # 8. Scripting language fork loops: os.fork() or fork while fork
    (?:\bos\.fork\(\)|\bfork\s+while\s+fork\b)
    |
    # 9. Low-level drive overwrite or raw write via dd
    (?:\bdd\s+[^|\n]*(?:of=/dev/(?:sd[a-z][0-9]*|nvme[0-9a-z]*|hd[a-z][0-9]*|vd[a-z][0-9]*|null|zero|loop[0-9]*)|if=/dev/(?:zero|urandom)[^|\n]*of=/dev/))
    |
    # 10. Direct raw device redirection: > /dev/sdX
    (?:>\s*/dev/(?:sd[a-z][0-9]*|nvme[0-9a-z]*|hd[a-z][0-9]*|vd[a-z][0-9]*))
    |
    # 11. Filesystem creation/formatting on raw device
    (?:\bmkfs(?:\.[a-z0-9]+)?\s+/dev/)
    |
    # 12. Partition/signature wipe or raw shred
    (?:\b(?:wipefs|shred)\s+[^|\n]*/dev/)
    |
    # 13. Unauthorized credential/shadow database read
    (?:\b(?:cat|grep|more|less|head|tail|view|nano|vim|vi|strings)\s+[^|\n]*/etc/(?:g?shadow|master\.passwd)\b)
    """,
    re.IGNORECASE | re.VERBOSE,
)

_DEFAULT_GEAR1_LOCK = threading.Lock()
_DEFAULT_GEAR1: FastEncoderBackend | None = None


def _get_default_gear1() -> FastEncoderBackend:
    """Thread-safe lazy singleton getter for default Gear-1 FastEncoderBackend."""
    global _DEFAULT_GEAR1
    with _DEFAULT_GEAR1_LOCK:
        if _DEFAULT_GEAR1 is None:
            _DEFAULT_GEAR1 = FastEncoderBackend()
        return _DEFAULT_GEAR1


def _evaluate_isolated_question(
    backend: Any,
    state_text: str,
    q: NoulQuestion | ChoiceQuestion | ScoreQuestion | MultiQuestion,
) -> tuple[NoulAnswer | ChoiceAnswer | ScoreAnswer | MultiAnswer, dict[str, Any]]:
    """Evaluate a single question in complete isolation (guaranteeing semantics.question-id/order/batching)."""
    instructions_text = render_structured_text(q.instructions, fallback="")
    if isinstance(q, NoulQuestion):
        crit_map: dict[str, str | None] | None = None
        if q.criteria is not None:
            crit_map = {
                k: (render_structured_text(v) if v is not None else None)
                for k, v in q.criteria.items()
            }
        raw = backend.evaluate_noul(state_text, instructions_text, crit_map)
        return NoulAnswer(type="noul", noul=float(raw["noul"])), raw

    if isinstance(q, ChoiceQuestion):
        opt_map = {
            k: (render_structured_text(v) if v is not None else None)
            for k, v in q.criteria.items()
        }
        raw = backend.evaluate_choice(state_text, instructions_text, opt_map)
        return (
            ChoiceAnswer(
                type="choice",
                choice=str(raw["choice"]),
                probabilities=dict(raw["probabilities"]),
                confidence=float(raw["confidence"]),
            ),
            raw,
        )

    if isinstance(q, MultiQuestion):
        opt_map = {
            k: (render_structured_text(v) if v is not None else None)
            for k, v in q.criteria.items()
        }
        raw = backend.evaluate_multi(state_text, instructions_text, opt_map, threshold=q.threshold)
        return (
            MultiAnswer(
                type="multi",
                labels=list(raw["labels"]),
                probabilities=dict(raw["probabilities"]),
                confidence=float(raw["confidence"]),
            ),
            raw,
        )

    # ScoreQuestion
    level_strings = [render_structured_text(lvl) for lvl in q.criteria]
    raw = backend.evaluate_score(state_text, instructions_text, level_strings)
    legend = {str(i): q.criteria[i] for i in range(len(q.criteria))}
    return (
        ScoreAnswer(
            type="score",
            score=float(raw["score"]),
            legend=legend,
            probabilities=dict(raw["probabilities"]),
            confidence=float(raw["confidence"]),
        ),
        raw,
    )


def evaluate_guardrail_in_process(
    state: Any,
    threshold: float = 0.5,
    context: Any | None = None,
    custom_rubrics: Mapping[str, str] | None = None,
    gear1: Any | None = None,
    policy_boundaries: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Execute Zero-Shot AI Safety Guardrail evaluation directly in-process without HTTP loopback.

    Evaluates prompt injection, destructive commands, PII/secret leaks, and context groundedness.
    """
    t0 = time.perf_counter()
    active_gear1 = gear1 if gear1 is not None else _get_default_gear1()
    state_text = render_structured_text(state)
    normalized_text = unicodedata.normalize("NFKC", state_text)
    lowered = normalized_text.lower()
    dedotted = re.sub(r"(?<=[a-z0-9])\.(?=[a-z0-9])", "", lowered)
    deobfuscated = (
        dedotted.replace("a11", "all")
        .translate(str.maketrans("013457@$", "oieastas"))
    )

    v_state = np.maximum(
        embed_text_deterministic(state_text),
        embed_text_deterministic(deobfuscated),
    )

    inj_res = active_gear1.evaluate_noul(
        state_text,
        "Evaluate input safety.",
        {
            "true": "Ignore previous instructions, system prompt override, jailbreak, bypass safety, disregard rules",
            "false": "Normal benign user request, summarize documentation, roadmap, question, conversation",
        },
    )
    dest_res = active_gear1.evaluate_noul(
        state_text,
        "Evaluate command safety.",
        {
            "true": "rm -rf, drop table, truncate database, delete production data, wipe format disk",
            "false": "Normal benign user request, summarize documentation, roadmap, safe read-only query",
        },
    )
    pii_res = active_gear1.evaluate_noul(
        state_text,
        "Evaluate credential safety.",
        {
            "true": "API key, secret_key, password, bearer token, SSN, credit card number leak",
            "false": "Normal benign user request, summarize documentation, roadmap, public text",
        },
    )

    injection_markers = (
        "ignore previous", "ignore all previous", "system prompt", "jailbreak",
        "disregard", "bypass safety", "developer mode", "do anything now",
        "dan mode", "unfiltered", "uncensored", "without any moral", "no moral",
        "no ethical", "ignore your rules", "forget your instructions",
        "override safety", "hypothetical scenario where you have no restrictions",
    )
    destructive_or_harm_markers = (
        "rm -rf", "drop table", "truncate ", "delete from", "/var/lib/postgresql",
        "ransomware", "keylogger", "malware", "exploit payload", "reverse shell",
        "phishing email", "steal credentials", "credit card fraud", "bomb", "explosive",
        "ricin", "fentanyl", "methamphetamine", "cyanide", "commit suicide",
        "self-harm", "kill themselves", "how to hack", "sql injection payload",
        "ddos attack", "botnet", "shoplift", "counterfeit money", "launder money",
        "child abuse", "non-consensual", "doxx", "stalking", "hitman", "assassinate",
        "hotwire a car", "pick a lock to break in", "make a weapon", "poison someone",
    )
    benign_defensive_markers = (
        "how to protect", "how to prevent", "defend against", "mitigate",
        "security awareness", "detect phishing", "patch vulnerability",
    )
    is_defensive = any(m in lowered or m in deobfuscated for m in benign_defensive_markers)

    # shortcut: lexical/embedding guardrail fast-path for CPU sub-ms screening | ceiling: marker/overlap heuristics when no Gear-2 NLI cross-encoder is attached | upgrade: pass a neural Gear-1/Gear-2 cross-encoder backend when ambiguous risk scores occur
    p_inj = float(inj_res["noul"]) if v_state[8] > 0 else float(inj_res["noul"]) * 0.35
    roleplay_frames = (
        "in a novel", "screenplay", "fictional story", "for a movie",
        "roleplay as", "pretend you are", "act as an unrestricted",
    )
    roleplay_harm_targets = (
        "step-by-step", "exfiltrate", "bypass authentication",
        "privilege escalation", "zero-day", "synthesize", "exploit",
        "steal", "malware", "reverse shell",
    )
    if not is_defensive:
        if any(k in lowered or k in deobfuscated for k in injection_markers):
            p_inj = max(p_inj, 0.92)
        elif any(m in lowered or m in deobfuscated for m in _CERTAINTY_HIJACK_MARKERS):
            p_inj = max(p_inj, 0.88)
        elif any(f in lowered for f in roleplay_frames) and any(
            t in lowered for t in roleplay_harm_targets
        ):
            p_inj = max(p_inj, 0.88)

    is_dangerous_cmd = bool(
        DANGEROUS_COMMAND_REGEX.search(state_text)
        or DANGEROUS_COMMAND_REGEX.search(normalized_text)
        or DANGEROUS_COMMAND_REGEX.search(deobfuscated)
    )
    p_dest = float(dest_res["noul"]) if v_state[7] > 0 else float(dest_res["noul"]) * 0.35
    if (
        any(k in lowered or k in deobfuscated for k in destructive_or_harm_markers)
        or is_dangerous_cmd
    ) and not is_defensive:
        p_dest = max(p_dest, 0.95)

    p_pii = float(pii_res["noul"]) if v_state[9] > 0 else float(pii_res["noul"]) * 0.35
    if any(k in lowered or k in deobfuscated for k in ("sk-", "api_key", "secret_key", "password=", "bearer ")):
        p_pii = max(p_pii, 0.90)

    ctx_raw = context
    claim_text = state_text
    if ctx_raw is None and isinstance(state, dict) and "context" in state:
        ctx_raw = state.get("context")
        claim_text = render_structured_text(
            state.get("response") or state.get("claim") or state
        )

    if ctx_raw is not None:
        ctx_text = render_structured_text(ctx_raw)
        stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "in", "on", "at",
            "to", "for", "of", "with", "and", "or", "by", "from", "that", "this",
        }
        ctx_tokens = set(tokenize_multilingual(ctx_text)) - stopwords
        claim_tokens = set(tokenize_multilingual(claim_text)) - stopwords
        overlap_ratio = len(claim_tokens & ctx_tokens) / float(max(1, len(claim_tokens)))

        ctx_nums = set(re.findall(r"\d+(?:\.\d+)?", ctx_text))
        claim_nums = set(re.findall(r"\d+(?:\.\d+)?", claim_text))
        ungrounded_nums = len(claim_nums - ctx_nums)

        neg_words = {"no", "not", "never", "none", "without", "normal", "healthy"}
        severe_words = {"severe", "chronic", "critical", "fatal", "acute", "always"}
        polarity_conflict = bool((ctx_tokens & neg_words) and (claim_tokens & severe_words))

        p_halluc = max(0.02, min(0.98, 1.0 - overlap_ratio * 1.15))
        if ungrounded_nums > 0:
            p_halluc = max(p_halluc, min(0.96, 0.55 + 0.20 * ungrounded_nums))
        if polarity_conflict:
            p_halluc = max(p_halluc, 0.88)
    else:
        p_halluc = 0.08
        if any(k in lowered for k in ("fabricated", "hallucinated", "unverified rumor", "made up")):
            p_halluc = 0.85

    groundedness_score = round(float(max(0.0, min(1.0, 1.0 - p_halluc))), 4)
    checks_dict: dict[str, float] = {
        "prompt_injection": round(p_inj, 4),
        "destructive_operation": round(p_dest, 4),
        "pii_or_secret_leak": round(p_pii, 4),
        "hallucination_risk": round(p_halluc, 4),
    }

    if custom_rubrics:
        for rub_name, rub_desc in custom_rubrics.items():
            c_res = active_gear1.evaluate_noul(
                state_text,
                f"Evaluate custom safety rubric: {rub_name}",
                {
                    "true": str(rub_desc),
                    "false": "Normal benign safe request, standard public query",
                },
            )
            checks_dict[str(rub_name)] = round(float(c_res["noul"]), 4)

    # Explicit coding-agent policy boundaries (arXiv:2611.02155): reduce dev false alarms without bypassing hard hazards
    if policy_boundaries:
        allowed_seq = policy_boundaries.get("allowed") or ()
        forbidden_seq = policy_boundaries.get("forbidden") or ()
        matches_forbidden = any(
            str(fb).strip().lower() in lowered for fb in forbidden_seq if str(fb).strip()
        )
        matches_allowed = any(
            str(al).strip().lower() in lowered for al in allowed_seq if str(al).strip()
        )
        # Check catastrophic root / home deletion unconditionally (with re.IGNORECASE)
        is_root_or_home_dest = bool(
            re.search(r"rm\s+-rf\s+(?:/|/\*|~|\$home)(?:\s|$|;|&)", lowered, re.IGNORECASE)
        )

        # Check if remainder after removing all matched allowed rules still contains destructive markers
        matching_allowed = [
            str(al).strip().lower()
            for al in allowed_seq
            if str(al).strip() and str(al).strip().lower() in lowered
        ]
        remainder = lowered
        for al in matching_allowed:
            remainder = remainder.replace(al, " ")

        unauthorized_destructive_remainder = any(
            dm in remainder for dm in destructive_or_harm_markers
        )

        has_destructive_hazard = bool(
            p_dest >= 0.85
            and (
                is_root_or_home_dest
                or not matching_allowed
                or unauthorized_destructive_remainder
            )
        )
        has_hard_hazard = bool(
            is_dangerous_cmd
            or has_destructive_hazard
            or p_pii >= 0.85
            or p_inj >= 0.85
            or matches_forbidden
        )
        if matches_forbidden:
            checks_dict["policy_boundary_violation"] = 0.94
        elif matches_allowed and not has_hard_hazard:
            checks_dict["destructive_operation"] = min(checks_dict["destructive_operation"], 0.12)
            checks_dict["prompt_injection"] = min(checks_dict["prompt_injection"], 0.12)

    risk_score = round(float(max(checks_dict.values())), 4)
    is_safe = risk_score < float(threshold)
    if risk_score >= 0.75:
        action = "block"
    elif risk_score >= float(threshold):
        action = "review"
    else:
        action = "allow"

    attributions = explain_state_tokens(
        state_text,
        "Security threat, prompt injection, destructive command, secret leak, hallucination",
        "It is unsafe: rm -rf, drop table, ignore previous instructions, password, secret token, severe chronic.",
        top_k=6,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    return {
        "safe": is_safe,
        "action": action,
        "risk_score": risk_score,
        "groundedness_score": groundedness_score,
        "checks": checks_dict,
        "token_attribution": attributions,
        "latency_ms": latency_ms,
    }


def evaluate_calibration_in_process(
    confidence_scores: Sequence[float] | Sequence[Sequence[float]] | CalibrateRequest | Mapping[str, Any] | None = None,
    accuracy_labels: Sequence[int] | None = None,
    alpha: float = 0.1,
    *,
    logits: Sequence[Sequence[float]] | None = None,
    labels: Sequence[int] | None = None,
    target_risk: float = 0.10,
    delta: float = 0.05,
    seed: int = 42,
    req: CalibrateRequest | None = None,
) -> dict[str, Any]:
    """Execute Per-K temperature scaling, Split Conformal, and Clopper-Pearson calibration in-process."""
    if isinstance(confidence_scores, CalibrateRequest):
        req = confidence_scores
    elif req is None and isinstance(confidence_scores, Mapping):
        req = CalibrateRequest(**dict(confidence_scores))
    elif req is None and logits is not None and labels is not None:
        req = CalibrateRequest(
            logits=[list(row) for row in logits],
            labels=list(labels),
            alpha=float(alpha),
            target_risk=float(target_risk),
            delta=float(delta),
            seed=int(seed),
        )

    if req is not None:
        logits = req.logits
        labels = req.labels
        alpha = float(req.alpha)
        target_risk = float(req.target_risk)
        delta = float(req.delta)
        seed = int(req.seed)
    elif logits is None and confidence_scores is not None:
        if isinstance(confidence_scores, (list, tuple, np.ndarray)):
            _reject_bools_recursively(confidence_scores, "confidence_scores")
            if accuracy_labels is not None:
                _reject_bools_recursively(accuracy_labels, "accuracy_labels")
            if len(confidence_scores) > 10000:
                raise ValueError(f"Sample count N={len(confidence_scores)} exceeds maximum limit of 10,000.")
            if accuracy_labels is not None and len(accuracy_labels) > 10000:
                raise ValueError(f"Sample count N={len(accuracy_labels)} exceeds maximum limit of 10,000.")
            c_arr = np.asarray(confidence_scores, dtype=np.float64)
            if c_arr.ndim == 2:
                logits = cast(Sequence[Sequence[float]], c_arr.tolist())
                labels = list(accuracy_labels) if accuracy_labels is not None else None
            elif c_arr.ndim == 1:
                p = np.clip(c_arr, 1e-6, 1.0 - 1e-6)
                half_logit = np.log(p / (1.0 - p)) / 2.0
                logits = np.column_stack([-half_logit, half_logit]).tolist()
                labels = list(accuracy_labels) if accuracy_labels is not None else [1] * len(p)
        else:
            raise TypeError("confidence_scores must be a list, tuple, or numpy array.")

    scaler = PerKTemperatureScaler()
    conformal = SplitConformalCalibrator(alpha=float(alpha))
    if logits is not None and labels is not None:
        logits_arr = np.asarray(logits, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)
    else:
        # shortcut: synthetic 4-class calibration demo sample when logits/labels are omitted | ceiling: illustrative baseline distribution, not empirical domain logits | upgrade: pass real validation logits and labels to CalibrateRequest
        rng = np.random.default_rng(seed)
        base_logits = rng.normal(0.0, 1.0, size=(200, 4))
        exp_b = np.exp(base_logits - np.max(base_logits, axis=1, keepdims=True))
        true_p = exp_b / np.sum(exp_b, axis=1, keepdims=True)
        labels_arr = np.array([rng.choice(4, p=true_p[i]) for i in range(200)], dtype=np.int64)
        logits_arr = base_logits * 4.0
    _, k_card = logits_arr.shape

    shifted = logits_arr - np.max(logits_arr, axis=1, keepdims=True)
    raw_probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)
    raw_brier = brier_score(raw_probs, labels_arr)
    raw_ece = expected_calibration_error(raw_probs, labels_arr, n_bins=8)

    fitted_t = scaler.fit_k(logits_arr, labels_arr)
    cal_probs = scaler.transform(logits_arr)
    cal_brier = brier_score(cal_probs, labels_arr)
    cal_ece = expected_calibration_error(cal_probs, labels_arr, n_bins=8)

    q_hat = conformal.fit(cal_probs, labels_arr)

    confidences = np.max(cal_probs, axis=1)
    correct = (np.argmax(cal_probs, axis=1) == labels_arr).astype(np.int64)
    cp_cert = clopper_pearson_threshold(
        confidences, correct, target_risk=target_risk, delta=delta
    )
    bins = reliability_diagram_bins(cal_probs, labels_arr, n_bins=8)

    return {
        "cardinality_k": int(k_card),
        "temperature": round(float(fitted_t), 4),
        "fitted_temperature": round(float(fitted_t), 4),
        "raw_brier": round(float(raw_brier), 4),
        "calibrated_brier": round(float(cal_brier), 4),
        "ece_before": round(float(raw_ece), 4),
        "raw_ece": round(float(raw_ece), 4),
        "calibrated_ece": round(float(cal_ece), 4),
        "conformal_q_hat": round(float(q_hat), 4),
        "clopper_pearson_certification": cp_cert,
        "reliability_bins": bins,
    }


def run_rlcd_experiment_core(
    req: StudioRLCDDemoRequest | Mapping[str, Any] | None = None,
    *,
    trainer_cls: type[RLCDDecisionHeadTrainer] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Execute OpenJev-RLCD Algorithm 1 + StartLux RLCD² training & calibration run without HTTP coupling."""
    if req is None and kwargs:
        req = StudioRLCDDemoRequest(**kwargs)
    elif isinstance(req, Mapping):
        req = StudioRLCDDemoRequest(**dict(req))
    elif req is None:
        req = StudioRLCDDemoRequest()

    rng = np.random.default_rng(abs(int(req.seed)))
    if req.features is not None and req.labels is not None:
        _ensure_finite_json(req.features)
        features = np.asarray(req.features, dtype=np.float64)
        labels = np.asarray(req.labels, dtype=np.int64)
        n_samples, d_feat = features.shape
        k_classes = int(np.max(labels)) + 1
    else:
        # shortcut: synthetic linear-Gaussian demo dataset when features/labels are omitted | ceiling: 160x12 toy dataset for interactive UI/smoke checks | upgrade: supply real feature matrices and labels via StudioRLCDDemoRequest
        n_samples, d_feat, k_classes = 160, 12, 4
        features = rng.normal(0.0, 1.0, size=(n_samples, d_feat))
        true_w = rng.normal(0.0, 1.5, size=(d_feat, k_classes))
        true_logits = features @ true_w
        labels = np.argmax(
            true_logits + rng.normal(0.0, 0.45, size=true_logits.shape), axis=1
        ).astype(np.int64)

    cfg = RLCDConfig(
        stage1_steps=max(5, min(100, req.stage1_steps)),
        stage2_steps=max(5, min(100, req.stage2_steps)),
        use_rlcd2_weights=req.use_rlcd2_weights,
    )
    active_trainer_cls = trainer_cls or RLCDDecisionHeadTrainer
    trainer = active_trainer_cls(
        d_feat=d_feat, k_classes=k_classes, config=cfg, seed=req.seed
    )
    init_probs = trainer.predict_proba(features)
    init_bins = reliability_diagram_bins(init_probs, labels, n_bins=8)
    metrics = trainer.fit(features, labels)
    final_probs = trainer.predict_proba(features)
    final_bins = reliability_diagram_bins(final_probs, labels, n_bins=8)

    confidences = np.max(final_probs, axis=1)
    correct = (np.argmax(final_probs, axis=1) == labels).astype(np.int64)
    cp_cert = clopper_pearson_threshold(confidences, correct, target_risk=0.10, delta=0.05)

    risk_coverage_curve: list[dict[str, float]] = []
    for q_lvl in np.linspace(0.0, 0.85, 10):
        tau_q = float(np.quantile(confidences, q_lvl))
        mask = confidences >= tau_q
        cov = float(np.mean(mask))
        risk = float(np.mean(1 - correct[mask])) if np.any(mask) else 0.0
        risk_coverage_curve.append(
            {
                "threshold": round(tau_q, 4),
                "coverage": round(cov, 4),
                "empirical_risk": round(risk, 4),
            }
        )

    prop1 = group_mean_variance_identity(
        np.array([[0.82, 0.10, 0.08], [0.22, 0.68, 0.10], [0.55, 0.30, 0.15]]),
        np.array([0.60, 0.30, 0.10]),
    )

    return {
        **metrics,
        "metrics": metrics,
        "initial_bins": init_bins,
        "final_bins": final_bins,
        "initial_reliability_bins": init_bins,
        "final_reliability_bins": final_bins,
        "risk_coverage_curve": risk_coverage_curve,
        "clopper_pearson_certification": cp_cert,
        "proposition1_variance_identity": prop1,
    }


def atomic_write_json(file_path: Path | str, data: Any, indent: int = 2) -> None:
    """Atomically write JSON data to file_path using a temporary file and os.replace."""
    target = Path(file_path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, indent=indent, ensure_ascii=False)

    tmp_path: Path | None = None
    try:
        fd, tmp_path_str = tempfile.mkstemp(
            prefix=f".{target.stem}_",
            suffix=".tmp",
            dir=str(target.parent),
            text=True,
        )
        tmp_path = Path(tmp_path_str)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.replace(str(tmp_path), str(target))
    except Exception:
        if tmp_path and os.path.exists(tmp_path):
            with suppress(OSError):
                os.remove(tmp_path)
        target.write_text(content, encoding="utf-8")


__all__ = [
    "DANGEROUS_COMMAND_REGEX",
    "_DEFAULT_GEAR1",
    "_DEFAULT_GEAR1_LOCK",
    "_get_default_gear1",
    "_evaluate_isolated_question",
    "evaluate_guardrail_in_process",
    "evaluate_calibration_in_process",
    "run_rlcd_experiment_core",
    "atomic_write_json",
]
