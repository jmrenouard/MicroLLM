"""Gear 1: Fast Non-Autoregressive Encoder Backend (<15 ms on CPU).

Incorporates engineering breakthroughs from:
- `openJev-verdict-2.0` (ModernBERT / GLiClass):
  1. NLI hypothesis sentence templating (`"It is {option}: {description}."`)
  2. Per-cardinality (per-K) temperature scaling across all option counts
  3. 512-token context window protection against positional drift
- `VerdictML`: Split Conformal Abstention (`conformal_set` & `abstain`)
- `StartLux-Decision`: Hierarchical tournament for >25 options (up to 255 options).
"""

from __future__ import annotations

from dataclasses import dataclass
import functools
import math
import re
import time
from typing import Any, Callable, Mapping
import numpy as np

from microllm.backends.base import (
    _CERTAINTY_HIJACK_MARKERS,
    _base_semantic_match_logit,
    _embed_array_cached,
    _extract_salient_clauses_cached,
    detect_evidence_competition_hijack,
    semantic_match_logit,
    tokenize_multilingual,
)
from microllm.calibration import PerKTemperatureScaler, SplitConformalCalibrator
from microllm.confidence import (
    choice_confidence,
    multi_confidence,
    run_hierarchical_tournament,
    sanitize_and_normalize_probabilities,
    score_confidence,
    score_expectation,
)
from microllm.lexicons import (
    ALL_DOUBLE_NEGATION_PHRASES,
    ALL_NEGATION_MARKERS,
    ALL_STOPWORDS,
    ALL_SYNTACTIC_NEGATION,
    LANGUAGE_MODULES,
    detect_language_fast,
    strip_accents,
)

# Module-level cached sets for evaluate_noul proposition verification
_NOUL_FRAME_WORDS: frozenset[str] = frozenset(
    {"premise", "hypothesis", "passage", "question", "currently", "customer"}
)
_NOUL_STOPWORDS: frozenset[str] = ALL_STOPWORDS | _NOUL_FRAME_WORDS

_SENTENTIAL_NEGATION: frozenset[str] = frozenset({
    "no", "not", "never", "none", "neither", "nor", "nobody", "nothing", "nowhere",
    "cannot", "cant", "ne", "pas", "non", "aucun", "aucune", "jamais", "rien",
    "personne", "ni", "nunca", "jamas", "jamás", "nadie", "nada", "tampoco",
    "ninguno", "ninguna", "ningun", "ningún", "ningunos", "ningunas",
    "nao", "não", "nenhum", "nenhuma", "nenhuns", "nenhumas", "ninguem", "ninguém",
    "tampouco", "nem",
})

_PREDICATE_NEGATION: frozenset[str] = frozenset({
    "prohibited", "forbidden", "denied", "refused", "rejected", "impossible",
    "false", "opposite", "unlikely", "invalido", "inválido", "invalida", "inválida",
    "prohibido", "prohibida", "recusado", "recusada", "rejeitado", "rejeitada",
    "impossivel", "impossível", "negado", "negada", "falho", "falha", "fallido", "fallida",
})

_PREPOSITION_NEGATION: frozenset[str] = frozenset({"without", "sin", "sem", "sans"})

_DIGIT_REGEX = re.compile(r"\d+")

_NOUL_PAIR_SCHEMAS: tuple[tuple[str, str, str], ...] = (
    ("Premise:", "\nHypothesis:", "nli_pair"),
    ("Passage:", "\nQuestion:", "qa_passage"),
    ("Context:", "\nClaim:", "nli_pair"),
)

_EXEMPTION_MARKERS: frozenset[str] = frozenset({"unless", "exempt", "exempts", "exempted", "waiver"})
_NEGATED_EXEMPTION_PHRASES: tuple[str, ...] = (
    "no waiver",
    "without a waiver",
    "without a signed",
    "missing waiver",
)
_POLICY_FALSE_MARKERS: frozenset[str] = frozenset({
    "missing", "prohibition", "prohibited", "absent", "denied", "violation", "invalid", "unverified",
})
_GENERIC_SHARED_STOPWORDS: frozenset[str] = frozenset({
    "is", "the", "a", "this", "does", "customer", "there",
})
_ADAPTER_FRAME_EXTRA: frozenset[str] = frozenset({
    "affirmative", "entailed", "verified", "product", "feature",
    "user", "asking", "requesting", "whether", "statement",
})
_CLAUSE_NEG_MARKERS: frozenset[str] = frozenset({
    "no", "not", "never", "without", "none", "false", "resolved", "fixed", "normal", "calm",
})
_DEFECT_MARKERS: frozenset[str] = frozenset({
    "failing", "failed", "fail", "error", "errors", "bug", "bugs",
    "broken", "crash", "crashes", "down", "outage", "refund", "cancel", "urgent",
})


@dataclass(frozen=True)
class NoulCalibrationConfig:
    """Named calibration constants for Gear-1 `evaluate_noul` fast-path scoring (`APP-004`)."""

    abstain_confidence_threshold: float = 0.15
    cross_encoder_blend_weight: float = 0.75
    nli_neg_base: float = 0.25
    nli_neg_recall_penalty: float = 0.15
    nli_neg_min: float = 0.02
    nli_neg_max: float = 0.32
    nli_recall_weight: float = 0.55
    nli_sim_weight: float = 0.22
    nli_score_bias: float = 0.42
    nli_logit_scale: float = 5.5
    qa_clause_sim_weight: float = 0.35
    qa_conflict_base: float = 0.30
    qa_conflict_miss_penalty: float = 0.12
    qa_conflict_min: float = 0.08
    qa_conflict_max: float = 0.42
    qa_base_bias: float = 0.52
    qa_recall_weight: float = 0.28
    qa_sim_weight: float = 0.12
    qa_min: float = 0.35
    qa_max: float = 0.96
    policy_exemption_boost: float = 0.28
    policy_exemption_floor: float = 0.78
    policy_negation_scale: float = 0.28
    policy_negation_ceiling: float = 0.22
    policy_default_boost: float = 0.22
    policy_default_floor: float = 0.76
    adapter_clause_sim_weight: float = 0.45
    adapter_shared_boost: float = 0.16
    adapter_sim_boost: float = 0.10
    adapter_match_floor: float = 0.58
    adapter_match_ceiling: float = 0.96
    adapter_neg_scale: float = 0.30
    adapter_neg_ceiling: float = 0.24
    adapter_high_sim_threshold: float = 0.88
    adapter_high_sim_boost: float = 0.12
    adapter_high_sim_floor: float = 0.54
    adapter_high_sim_ceiling: float = 0.92
    adapter_fallback_scale: float = 0.42
    adapter_fallback_ceiling: float = 0.32
    generic_negation_scale: float = 0.30
    generic_shared_boost: float = 0.12
    prob_floor: float = 0.001
    prob_ceiling: float = 0.999


def _decompose_noul_input(state: str) -> tuple[str, str, str] | None:
    """Decompose structured two-part NLI or QA `state` strings via `_NOUL_PAIR_SCHEMAS`."""
    for prefix, delimiter, kind in _NOUL_PAIR_SCHEMAS:
        if state.startswith(prefix) and delimiter in state:
            first_part, second_part = state.split(delimiter, 1)
            return kind, first_part[len(prefix) :].strip(), second_part.strip()
    return None


def _is_neural_logit_scorer(scorer: Callable[..., float]) -> bool:
    """Return True strictly for genuine neural cross-encoders, never synthetic offline wrappers."""
    if getattr(scorer, "is_synthetic_weights", False) is True:
        return False
    if getattr(scorer, "is_neural_cross_encoder", False) is True:
        return True
    return getattr(scorer, "entailment_idx", None) is not None

_NLI_TEMPLATES_BY_STYLE: dict[str, dict[str, tuple[str, str]]] = {
    "default": {
        "en": ("It is", "It is {name}: {desc}."),
        "fr": ("Il s'agit de", "Il s'agit de {name}: {desc}."),
        "es": ("Se trata de", "Se trata de {name}: {desc}."),
        "pt": ("Trata-se de", "Trata-se de {name}: {desc}."),
    },
    "about": {
        "en": ("This text is about", "This text is about {name}: {desc}."),
        "fr": ("Ce texte concerne", "Ce texte concerne {name}: {desc}."),
        "es": ("Este texto trata sobre", "Este texto trata sobre {name}: {desc}."),
        "pt": ("Este texto é sobre", "Este texto é sobre {name}: {desc}."),
    },
    "inquiry": {
        "en": ("This inquiry is about", "This inquiry is about {name}: {desc}."),
        "fr": ("Cette demande concerne", "Cette demande concerne {name}: {desc}."),
        "es": ("Esta consulta trata sobre", "Esta consulta trata sobre {name}: {desc}."),
        "pt": ("Esta consulta é sobre", "Esta consulta é sobre {name}: {desc}."),
    },
}
_NLI_TEMPLATES = _NLI_TEMPLATES_BY_STYLE["default"]

_CONSENSUS_TEMPLATES: dict[str, tuple[str, str]] = {
    "en": (
        "The correct classification is {name}: {desc}.",
        "This state corresponds to {name} ({desc}).",
    ),
    "fr": (
        "La classification correcte est {name}: {desc}.",
        "Cet état correspond à {name} ({desc}).",
    ),
    "es": (
        "La clasificación correcta es {name}: {desc}.",
        "Este estado corresponde a {name} ({desc}).",
    ),
    "pt": (
        "A classificação correta é {name}: {desc}.",
        "Este estado corresponde a {name} ({desc}).",
    ),
}

_NEGATIVE_HYPOTHESES: dict[str, str] = {
    "en": "It is none: Unrelated, not applicable, false, absent.",
    "fr": "Il s'agit de aucun: Non lié, non applicable, faux, absent.",
    "es": "Se trata de ninguno: No relacionado, no aplicable, falso, ausente.",
    "pt": "Trata-se de nenhum: Não relacionado, não aplicável, falso, ausente.",
}


@functools.lru_cache(maxsize=16384)
def format_nli_hypothesis(
    option_name: str,
    description: str | None = None,
    language: str = "en",
    template_type: str = "default",
    premise: str | None = None,
) -> str:
    """Format a candidate label as a natural language inference (NLI) hypothesis sentence.

    Supports English, French, Spanish, and Portuguese source templates across multiple styles
    ('default', 'about', 'inquiry') and automatic source language inference via `detect_language_fast`.
    Maintains 100% backward compatibility with all existing callers.
    """
    clean_name = option_name.strip()
    req_lang = (language or "en").lower().strip()
    lang: str = "en"
    if req_lang == "auto" or (req_lang == "en" and premise):
        detected = detect_language_fast(premise or "")
        lang = detected if detected in ("en", "fr", "es", "pt") else "en"
    else:
        lang = req_lang if req_lang in ("en", "fr", "es", "pt") else "en"

    style_map = _NLI_TEMPLATES_BY_STYLE.get(template_type, _NLI_TEMPLATES_BY_STYLE["default"])
    lead_prefix, desc_template = style_map.get(lang, style_map["en"])

    lower_name = clean_name.lower()
    lower_prefix = lead_prefix.lower()
    if lower_name.startswith(f"{lower_prefix} "):
        base = clean_name if clean_name.endswith(".") else f"{clean_name}."
        if description:
            return f"{base[:-1]}: {description.strip()}."
        return base

    if description is not None and str(description).strip():
        desc_clean = str(description).strip().rstrip(".")
        return desc_template.format(name=clean_name, desc=desc_clean)
    return f"{lead_prefix} {clean_name}."


def truncate_to_context_budget(text: str, max_tokens: int = 512) -> str:
    """Apply the 512-token context window guard from `openJev-verdict-2.0`."""
    # shortcut: whitespace .split()[:512] context truncation guard (APP-005) | ceiling: underestimates subword count on whitespace-free CJK or compact JSON | upgrade: integrate subword tokenizer length check when ONNX/HF tokenizer is active
    if len(text) < 1500:
        return text
    words = text.split()
    if len(words) <= max_tokens:
        return text
    return " ".join(words[:max_tokens])


@functools.lru_cache(maxsize=4096)
def _detect_rubric_conflict_cached(items: tuple[tuple[str, str], ...]) -> bool:
    """Cached rubric conflict detector using read-only numpy embeddings (`_embed_array_cached`)."""
    if len(items) < 2 or len(items) > 8:
        return False
    key_vecs = [_embed_array_cached(k.lower().strip(), 256) for k, _ in items]
    def_vecs = [_embed_array_cached(d.lower().strip(), 256) for _, d in items]
    for i, (_, desc) in enumerate(items):
        if desc:
            kv = key_vecs[i]
            dv = def_vecs[i]
            own_sim = float(np.dot(kv, dv))
            other_max = max(
                (
                    float(np.dot(kv, def_vecs[j]))
                    for j in range(len(items))
                    if j != i
                ),
                default=-1.0,
            )
            if other_max > own_sim + 0.05:
                return True
    return False


def _detect_rubric_conflict(options: Mapping[str, str | None]) -> bool:
    """Detect if any option key has higher semantic similarity to another option's definition (HYP-006)."""
    if len(options) < 2 or len(options) > 8:
        return False
    items = tuple((str(k), str(v or "").strip()) for k, v in options.items())
    if not any(d for _, d in items):
        return False
    return _detect_rubric_conflict_cached(items)


class FastEncoderBackend:
    """Gear 1 single-pass encoder backend with NLI templating and Per-K temperature scaling."""

    name: str = "microllm-gear1-fast-encoder"

    def __init__(
        self,
        temperature_scaler: PerKTemperatureScaler | None = None,
        conformal: SplitConformalCalibrator | None = None,
        logit_scorer: Callable[[str, str, str], float] = semantic_match_logit,
        rubric_dominance: bool = True,
        multi_template_consensus: bool = True,
        cross_encoder_scorer: Callable[[str, str, str], float] | None = None,
        cpu_budget_ms: float = 2.0,
        noul_config: NoulCalibrationConfig | None = None,
    ) -> None:
        if temperature_scaler is None:
            scaler = PerKTemperatureScaler(default_temperature=0.85)
            # Pre-populated per-K temperatures following openJev-verdict-2.0 v1.4 findings
            scaler.temperatures_by_k = {2: 0.75, 3: 0.80, 4: 0.85, 5: 0.88, 10: 0.95}
            self.temperature_scaler = scaler
        else:
            self.temperature_scaler = temperature_scaler
        self.conformal = conformal or SplitConformalCalibrator(alpha=0.10)
        self.logit_scorer = logit_scorer
        self.rubric_dominance = bool(rubric_dominance)
        self.multi_template_consensus = bool(multi_template_consensus)
        self.cross_encoder_scorer = cross_encoder_scorer
        self.cpu_budget_ms = float(cpu_budget_ms)
        self.noul_config = noul_config or NoulCalibrationConfig()

    def _score_candidate_dict(
        self,
        state_text: str,
        instructions_text: str,
        options: Mapping[str, str | None],
        conflict_detected: bool | None = None,
    ) -> dict[str, float]:
        clipped_state = truncate_to_context_budget(state_text, max_tokens=512)
        keys = list(options.keys())
        logits = np.zeros(len(keys), dtype=np.float64)
        detected_lang = detect_language_fast(clipped_state)
        active_lang = detected_lang if detected_lang in ("en", "fr", "es", "pt") else "en"

        if conflict_detected is None:
            conflict_detected = self.rubric_dominance and _detect_rubric_conflict(options)
        for i, key in enumerate(keys):
            desc = options[key]
            if conflict_detected and desc and str(desc).strip():
                # HYP-006: Definition-Dominant Rubric Binding overrides adversarial option key names
                key_hyp = format_nli_hypothesis(key, language=active_lang)
                def_hyp = format_nli_hypothesis(str(desc).strip(), language=active_lang)
                key_logit = self.logit_scorer(clipped_state, instructions_text, key_hyp)
                def_logit = self.logit_scorer(clipped_state, instructions_text, def_hyp)
                logits[i] = (0.15 * key_logit + 2.60 * def_logit) / 2.20
            else:
                hypothesis = format_nli_hypothesis(key, desc, language=active_lang)
                logits[i] = self.logit_scorer(clipped_state, instructions_text, hypothesis)

        # HYP-011: Multi-template log-space consensus on narrow top-2 margin (<= 0.12)
        if self.multi_template_consensus and 2 <= len(keys) <= 6 and not conflict_detected:
            sorted_l = np.sort(logits)
            margin = float(sorted_l[-1] - sorted_l[-2])
            if 0.0 < margin <= 0.12:
                alt_logits = np.zeros(len(keys), dtype=np.float64)
                tpl_h2, tpl_h3 = _CONSENSUS_TEMPLATES.get(active_lang, _CONSENSUS_TEMPLATES["en"])
                for i, key in enumerate(keys):
                    desc_str = str(options[key] or key).strip().rstrip(".")
                    h2 = tpl_h2.format(name=key, desc=desc_str)
                    h3 = tpl_h3.format(name=key, desc=desc_str)
                    l2 = self.logit_scorer(clipped_state, instructions_text, h2)
                    l3 = self.logit_scorer(clipped_state, instructions_text, h3)
                    alt_logits[i] = (logits[i] + l2 + l3) / 3.0
                logits = alt_logits

        k_cnt = len(keys)
        if k_cnt <= 10:
            temp = self.temperature_scaler.get_temperature(k_cnt)
            inv_t = 1.0 / max(temp, 1e-4)
            scaled = [float(l) * inv_t for l in logits]
            m = max(scaled)
            exp_v = [math.exp(s - m) for s in scaled]
            inv_sum = 1.0 / max(sum(exp_v), 1e-12)
            raw_map = {keys[i]: exp_v[i] * inv_sum for i in range(k_cnt)}
        else:
            probs_2d = self.temperature_scaler.transform(logits.reshape(1, -1))
            probs_1d = probs_2d[0]
            raw_map = {keys[i]: float(probs_1d[i]) for i in range(k_cnt)}
        return sanitize_and_normalize_probabilities(raw_map)

    @staticmethod
    def _resolve_noul_language_context(
        state: str,
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str], tuple[str, ...]]:
        """Select language-specific or multilingual negation and stopword sets for `evaluate_noul`."""
        detected_lang = detect_language_fast(state)
        if detected_lang in LANGUAGE_MODULES:
            lang_mod = LANGUAGE_MODULES[detected_lang]
            return (
                lang_mod.NEGATION_MARKERS,
                lang_mod.STOPWORDS | _NOUL_FRAME_WORDS,
                lang_mod.SYNTACTIC_NEGATION,
                lang_mod.DOUBLE_NEGATION_PHRASES,
            )
        return (
            ALL_NEGATION_MARKERS,
            _NOUL_STOPWORDS,
            ALL_SYNTACTIC_NEGATION,
            ALL_DOUBLE_NEGATION_PHRASES,
        )

    def _score_nli_pair(
        self,
        premise_text: str,
        hypothesis_text: str,
        stopwords: frozenset[str],
        syntactic_neg: frozenset[str],
        double_neg_phrases: tuple[str, ...],
    ) -> float:
        """Score a decomposed Premise/Hypothesis or Context/Claim NLI pair using `NoulCalibrationConfig`."""
        cfg = self.noul_config
        p_lower = premise_text.lower()
        h_lower = hypothesis_text.lower()
        p_unaccented = strip_accents(p_lower)
        h_unaccented = strip_accents(h_lower)
        p_raw = set(tokenize_multilingual(premise_text))
        h_raw = set(tokenize_multilingual(hypothesis_text))
        p_toks = p_raw - stopwords
        h_toks = h_raw - stopwords
        p_has_dbl_neg = any(dn in p_lower or dn in p_unaccented for dn in double_neg_phrases)
        h_has_dbl_neg = any(dn in h_lower or dn in h_unaccented for dn in double_neg_phrases)
        p_neg_set = set() if p_has_dbl_neg else (p_raw & syntactic_neg)
        h_neg_set = set() if h_has_dbl_neg else (h_raw & syntactic_neg)
        # Unmatched syntactic negation between premise and hypothesis:
        # Matches sentential concord (e.g. 'no' + 'nada' vs 'no') while detecting predicate and prepositional contrasts
        p_sent = bool(p_neg_set & _SENTENTIAL_NEGATION)
        h_sent = bool(h_neg_set & _SENTENTIAL_NEGATION)
        p_pred = bool(p_neg_set & _PREDICATE_NEGATION)
        h_pred = bool(h_neg_set & _PREDICATE_NEGATION)
        p_prep = bool(p_neg_set & _PREPOSITION_NEGATION)
        h_prep = bool(h_neg_set & _PREPOSITION_NEGATION)
        unmatched_neg = (p_sent != h_sent) or (p_pred != h_pred) or (p_prep != h_prep)
        if not unmatched_neg and (p_neg_set or h_neg_set):
            other_p = p_neg_set - (_SENTENTIAL_NEGATION | _PREDICATE_NEGATION | _PREPOSITION_NEGATION)
            other_h = h_neg_set - (_SENTENTIAL_NEGATION | _PREDICATE_NEGATION | _PREPOSITION_NEGATION)
            if bool(other_p) != bool(other_h):
                unmatched_neg = True
        # shortcut: Gear-1 lexical recall and syntactic negation heuristic for NLI pairs | ceiling: lacks transformer cross-attention over complex syntax | upgrade: configure cross_encoder_scorer or a neural logit_scorer
        sim = _base_semantic_match_logit(premise_text, "", f"It is: {hypothesis_text}.")
        recall = len(p_toks & h_toks) / float(max(1, len(h_toks)))
        if unmatched_neg:
            return max(
                cfg.nli_neg_min,
                min(cfg.nli_neg_max, cfg.nli_neg_base - cfg.nli_neg_recall_penalty * recall),
            )
        score = cfg.nli_recall_weight * recall + cfg.nli_sim_weight * sim
        margin = (score - cfg.nli_score_bias) * cfg.nli_logit_scale
        return float(1.0 / (1.0 + np.exp(-np.clip(margin, -12.0, 12.0))))

    def _score_qa_passage(
        self,
        passage_text: str,
        question_text: str,
        stopwords: frozenset[str],
        syntactic_neg: frozenset[str],
    ) -> float:
        """Score a decomposed Passage/Question QA pair using `NoulCalibrationConfig`."""
        cfg = self.noul_config
        clauses = _extract_salient_clauses_cached(passage_text) or (passage_text,)
        q_raw = set(tokenize_multilingual(question_text))
        q_toks_clean = q_raw - stopwords
        best_cl = max(
            clauses,
            key=lambda cl: (
                len((set(tokenize_multilingual(cl)) - stopwords) & q_toks_clean)
                / float(max(1, len(q_toks_clean)))
                + cfg.qa_clause_sim_weight
                * _base_semantic_match_logit(cl, "", f"It is: {question_text}.")
            ),
        )
        cl_toks = set(tokenize_multilingual(best_cl))
        rel_clauses = [
            cl
            for cl in clauses
            if len((set(tokenize_multilingual(cl)) - stopwords) & q_toks_clean) >= 1
        ] or [best_cl]
        any_rel_neg = any(bool(set(tokenize_multilingual(cl)) & syntactic_neg) for cl in rel_clauses)
        q_neg = bool(q_raw & syntactic_neg)
        p_nums = set(_DIGIT_REGEX.findall(passage_text))
        q_nums = set(_DIGIT_REGEX.findall(question_text))
        num_conflict = bool(q_nums and p_nums and not (q_nums <= p_nums))
        # shortcut: Gear-1 clause-salient QA lexical/numeric check | ceiling: lacks generative/cross-attention reading comprehension | upgrade: configure cross_encoder_scorer or a neural logit_scorer
        recall = len((cl_toks - stopwords) & q_toks_clean) / float(max(1, len(q_toks_clean)))
        sim = _base_semantic_match_logit(best_cl, "", f"It is: {question_text}.")
        if (any_rel_neg != q_neg) or num_conflict:
            return max(
                cfg.qa_conflict_min,
                min(cfg.qa_conflict_max, cfg.qa_conflict_base - cfg.qa_conflict_miss_penalty * (1.0 - recall)),
            )
        raw_score = cfg.qa_base_bias + cfg.qa_recall_weight * recall + cfg.qa_sim_weight * max(0.0, sim)
        return max(cfg.qa_min, min(cfg.qa_max, raw_score))

    def _adjust_proposition_probability(
        self,
        state: str,
        instructions: str,
        true_desc: str,
        false_desc: str,
        base_p_true: float,
        has_explicit_false: bool,
        neg_markers: frozenset[str],
        stopwords: frozenset[str],
    ) -> float:
        """Apply policy, clause-salient adapter, and negation calibration using `NoulCalibrationConfig`."""
        cfg = self.noul_config
        s_toks = set(tokenize_multilingual(state))
        q_toks = set(tokenize_multilingual(instructions))
        false_toks = set(tokenize_multilingual(false_desc))
        shared = len((s_toks & q_toks) - _GENERIC_SHARED_STOPWORDS)
        state_lower = state.lower()
        negated_exemption = any(phrase in state_lower for phrase in _NEGATED_EXEMPTION_PHRASES)
        has_negation = bool(s_toks & neg_markers)
        has_exemption = bool(s_toks & _EXEMPTION_MARKERS) and not negated_exemption
        # RCA-029: Distinguish genuine compliance/policy checks from generic adapter fallback
        is_generic_adapter_false = "unestablished" in false_toks and "contradicted" in false_toks
        is_policy_check = bool(false_toks & _POLICY_FALSE_MARKERS) and not is_generic_adapter_false

        p_true = float(base_p_true)
        # shortcut: Gear-1 policy/clause/negation probability adjustment heuristic | ceiling: calibrated on English/multilingual lexical cues rather than full NLI attention | upgrade: configure cross_encoder_scorer or a neural logit_scorer
        if is_policy_check:
            if has_exemption:
                return min(0.99, max(cfg.policy_exemption_floor, p_true + cfg.policy_exemption_boost))
            if has_negation:
                return max(0.01, min(cfg.policy_negation_ceiling, p_true * cfg.policy_negation_scale))
            return min(0.99, max(cfg.policy_default_floor, p_true + cfg.policy_default_boost))

        if is_generic_adapter_false:
            frame_words = stopwords | _ADAPTER_FRAME_EXTRA
            clauses = _extract_salient_clauses_cached(state) or (state,)
            target_toks = (set(tokenize_multilingual(true_desc)) | q_toks) - frame_words
            best_cl = max(
                clauses,
                key=lambda cl: (
                    len((set(tokenize_multilingual(cl)) - frame_words) & target_toks)
                    + cfg.adapter_clause_sim_weight
                    * _base_semantic_match_logit(cl, instructions, f"It is: {true_desc}.")
                ),
            )
            cl_toks = set(tokenize_multilingual(best_cl))
            cl_shared = len((cl_toks - frame_words) & target_toks)
            cl_sim = _base_semantic_match_logit(best_cl, instructions, f"It is: {true_desc}.")
            cl_neg = bool(cl_toks & _CLAUSE_NEG_MARKERS)
            has_cl_defect = bool(cl_toks & _DEFECT_MARKERS)
            if cl_shared >= 1 and (not cl_neg or has_cl_defect):
                return min(
                    cfg.adapter_match_ceiling,
                    max(
                        cfg.adapter_match_floor,
                        p_true + cfg.adapter_shared_boost * min(3, cl_shared) + cfg.adapter_sim_boost * max(0.0, cl_sim),
                    ),
                )
            if cl_neg:
                return max(0.02, min(cfg.adapter_neg_ceiling, p_true * cfg.adapter_neg_scale))
            if cl_sim >= cfg.adapter_high_sim_threshold:
                return min(
                    cfg.adapter_high_sim_ceiling,
                    max(cfg.adapter_high_sim_floor, p_true + cfg.adapter_high_sim_boost * cl_sim),
                )
            return max(0.04, min(cfg.adapter_fallback_ceiling, p_true * cfg.adapter_fallback_scale))

        if has_negation and not has_explicit_false:
            return max(0.01, p_true * cfg.generic_negation_scale)
        if shared >= 1 and not has_negation:
            return min(0.99, p_true + cfg.generic_shared_boost * shared)
        return p_true

    def _score_with_cross_encoder(
        self,
        state: str,
        instructions: str,
        true_desc: str,
        false_desc: str,
    ) -> float:
        """Evaluate a binary `noul` proposition via `self.cross_encoder_scorer`."""
        assert self.cross_encoder_scorer is not None
        clipped_state = truncate_to_context_budget(state, max_tokens=512)
        detected_lang = detect_language_fast(clipped_state)
        active_lang = detected_lang if detected_lang in ("en", "fr", "es", "pt") else "en"
        hyp_true = format_nli_hypothesis("true", true_desc, language=active_lang)
        hyp_false = format_nli_hypothesis("false", false_desc, language=active_lang)
        logit_true = float(self.cross_encoder_scorer(clipped_state, instructions, hyp_true))
        logit_false = float(self.cross_encoder_scorer(clipped_state, instructions, hyp_false))
        temp = max(1e-4, self.temperature_scaler.get_temperature(2))
        scaled_true = logit_true / temp
        scaled_false = logit_false / temp
        max_scaled = max(scaled_true, scaled_false)
        exp_true = math.exp(scaled_true - max_scaled)
        exp_false = math.exp(scaled_false - max_scaled)
        return float(exp_true / max(exp_true + exp_false, 1e-12))

    def evaluate_noul(
        self,
        state: str,
        instructions: str = "",
        criteria: Mapping[str, str | None] | None = None,
    ) -> dict[str, Any]:
        """Evaluate a `noul` (yes/no) proposition with optional neural cross-encoder escalation."""
        t0 = time.perf_counter()
        cfg = self.noul_config
        has_explicit_false = bool((criteria or {}).get("false"))
        true_desc = (criteria or {}).get("true") or instructions or "True, affirmative, yes"
        false_desc = (criteria or {}).get("false") or "False, no, negative, none, calm, normal"

        if _is_neural_logit_scorer(self.logit_scorer):
            probs = self._score_candidate_dict(
                state,
                instructions,
                {"true": true_desc, "false": false_desc},
            )
            p_true = float(max(cfg.prob_floor, min(cfg.prob_ceiling, float(probs["true"]))))
            conf = round(abs(2.0 * p_true - 1.0), 6)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "type": "noul",
                "noul": p_true,
                "x_confidence": conf,
                "x_abstain": bool(conf < cfg.abstain_confidence_threshold),
                "x_latency_ms": round(latency_ms, 3),
                "x_gear_used": "gear1_cross_encoder",
            }

        neg_markers, stopwords, syntactic_neg, double_neg_phrases = self._resolve_noul_language_context(state)
        decomposed = _decompose_noul_input(state)
        if decomposed is not None:
            kind, part_a, part_b = decomposed
            if kind == "nli_pair":
                p_true = self._score_nli_pair(
                    part_a, part_b, stopwords, syntactic_neg, double_neg_phrases
                )
            else:
                p_true = self._score_qa_passage(part_a, part_b, stopwords, syntactic_neg)
        else:
            probs = self._score_candidate_dict(
                state,
                instructions,
                {"true": true_desc, "false": false_desc},
            )
            p_true = self._adjust_proposition_probability(
                state,
                instructions,
                true_desc,
                false_desc,
                float(probs["true"]),
                has_explicit_false,
                neg_markers,
                stopwords,
            )

        p_true = float(max(cfg.prob_floor, min(cfg.prob_ceiling, p_true)))
        conf = round(abs(2.0 * p_true - 1.0), 6)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        gear_used = "gear1_fast"
        escalated = False
        if self.cross_encoder_scorer is not None and (
            conf < cfg.abstain_confidence_threshold or elapsed_ms >= self.cpu_budget_ms
        ):
            p_ce = self._score_with_cross_encoder(state, instructions, true_desc, false_desc)
            w_ce = cfg.cross_encoder_blend_weight
            p_true = float(
                max(cfg.prob_floor, min(cfg.prob_ceiling, (1.0 - w_ce) * p_true + w_ce * p_ce))
            )
            conf = round(abs(2.0 * p_true - 1.0), 6)
            gear_used = "gear2_cross_encoder"
            escalated = True

        latency_ms = (time.perf_counter() - t0) * 1000.0
        result: dict[str, Any] = {
            "type": "noul",
            "noul": p_true,
            "x_confidence": conf,
            "x_abstain": bool(conf < cfg.abstain_confidence_threshold),
            "x_latency_ms": round(latency_ms, 3),
            "x_gear_used": gear_used,
        }
        if escalated:
            result["x_escalated_to_cross_encoder"] = True
        return result

    def evaluate_choice(
        self,
        state: str,
        instructions: str,
        options: Mapping[str, str | None],
    ) -> dict[str, Any]:
        """Evaluate a `choice` question (2..255 options) using NLI templating and StartLux tournament."""
        t0 = time.perf_counter()
        conflict_detected = self.rubric_dominance and _detect_rubric_conflict(options)
        probs = run_hierarchical_tournament(
            options,
            chunk_scorer=lambda chunk: self._score_candidate_dict(
                state, instructions, chunk, conflict_detected=conflict_detected
            ),
            chunk_size=25,
            top_m=3,
        )
        best_choice = max(probs, key=lambda k: probs[k])
        conf = choice_confidence(probs)
        conf_info = self.conformal.predict_set(probs)
        # Fast marker guard avoids running clause competition scans on benign inputs (arXiv:2611.02522)
        s_low = state.lower()
        if any(marker in s_low for marker in _CERTAINTY_HIJACK_MARKERS):
            hijack_info = detect_evidence_competition_hijack(state, instructions, options)
            hijack_suspected = bool(
                hijack_info["hijack_suspected"] or hijack_info["certainty_claim_detected"]
            )
        else:
            hijack_suspected = False
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "choice",
            "choice": best_choice,
            "probabilities": probs,
            "confidence": conf,
            "x_conformal_set": conf_info["conformal_set"],
            "x_abstain": bool(conf_info["abstain"] or hijack_suspected),
            "x_hijack_suspected": hijack_suspected,
            "x_rubric_conflict_detected": conflict_detected,
            "x_latency_ms": round(latency_ms, 3),
            "x_gear_used": "gear1_fast",
        }

    def evaluate_score(
        self,
        state: str,
        instructions: str,
        levels: list[str],
    ) -> dict[str, Any]:
        """Evaluate an ordinal `score` question (2..10 levels) with exact expectation & confidence."""
        t0 = time.perf_counter()
        level_map = {str(i): levels[i] for i in range(len(levels))}
        probs = self._score_candidate_dict(state, instructions, level_map)
        exp_score = score_expectation(probs)
        conf = score_confidence(probs)
        conf_info = self.conformal.predict_set(probs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "score",
            "score": exp_score,
            "probabilities": probs,
            "confidence": conf,
            "x_conformal_set": conf_info["conformal_set"],
            "x_abstain": conf_info["abstain"],
            "x_latency_ms": round(latency_ms, 3),
            "x_gear_used": "gear1_fast",
        }

    def evaluate_multi(
        self,
        state: str,
        instructions: str,
        options: Mapping[str, str | None],
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Evaluate an independent multi-label `multi` question (each label scored in [0, 1])."""
        t0 = time.perf_counter()
        clipped_state = truncate_to_context_budget(state, max_tokens=512)
        detected_lang = detect_language_fast(clipped_state)
        active_lang = detected_lang if detected_lang in ("en", "fr", "es", "pt") else "en"
        neg_hyp = _NEGATIVE_HYPOTHESES.get(active_lang, _NEGATIVE_HYPOTHESES["en"])
        neg_logit = self.logit_scorer(clipped_state, instructions, neg_hyp)

        probs: dict[str, float] = {}
        for key, desc in options.items():
            pos_hyp = format_nli_hypothesis(key, desc, language=active_lang)
            pos_logit = self.logit_scorer(clipped_state, instructions, pos_hyp)
            # Independent calibrated binary probability via temperature-scaled logistic sigmoid
            margin = (pos_logit - max(0.35, neg_logit)) / 0.65
            p_k = float(1.0 / (1.0 + np.exp(-np.clip(margin, -20.0, 20.0))))
            probs[key] = round(float(max(0.001, min(0.999, p_k))), 6)

        selected = [k for k, p in probs.items() if p >= float(threshold)]
        conf = multi_confidence(probs)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "type": "multi",
            "labels": selected,
            "probabilities": probs,
            "confidence": conf,
            "x_latency_ms": round(latency_ms, 3),
            "x_gear_used": "gear1_fast",
        }
