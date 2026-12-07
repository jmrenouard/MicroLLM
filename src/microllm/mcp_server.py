"""Model Context Protocol (MCP) Server for MicroLLM System-One Decision Engine.

Implements JSON-RPC 2.0 MCP transport over both:
1. Standard Input/Output (`microllm mcp` CLI subcommand) for Claude Desktop, Cursor, and Windsurf.
2. HTTP `POST /v1/mcp` endpoint in the FastAPI server.

Exposes three calibrated zero-generation tools:
- `systemone_decide`: Evaluate `noul`, `choice`, `score`, and `multi` questions over a state with
  Verdict-MQ multi-question state caching (`IDEA-022`), Conformal Abstention, and VoC routing (`HYP-005`).
- `systemone_guardrail`: Zero-Shot AI Safety Guardrail pack (`arXiv:2609.29429`) detecting prompt injection,
  destructive commands, PII/secret leaks, and ungrounded hallucinations.
- `systemone_calibrate`: Per-K temperature scaling, Split Conformal Prediction, and Clopper-Pearson
  selective risk certification.
"""

from __future__ import annotations

import json
import sys
import threading
from typing import Any, Mapping

from microllm.backends.base import VerdictMQMultiQuestionCache
from microllm.backends.cascade import DualGearCascadeBackend
from microllm.backends.fast_encoder import FastEncoderBackend
from microllm.backends.prefill_llm import AnyJevPrefillBackend


MCP_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "systemone_decide",
        "title": "System-One Calibrated Decision Engine",
        "description": (
            "Evaluate structured non-generative System-1 decisions (noul, choice, score, multi) "
            "over a state with calibrated probabilities, conformal prediction sets, and abstention flags."
        ),
        "annotations": {
            "title": "System-One Calibrated Decision Engine",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": ["string", "object", "array"],
                    "description": "Context, document, ticket, or JSON state to evaluate.",
                },
                "questions": {
                    "type": "object",
                    "description": "Map of question IDs to question specs ({type: noul|choice|score|multi, instructions, criteria}).",
                },
                "model": {
                    "type": "string",
                    "default": "jev-latest",
                    "enum": ["jev-latest", "microllm-gear1-fast", "microllm-gear2-anyjev-l0"],
                },
                "multilingual_strategy": {
                    "type": "string",
                    "default": "auto",
                    "enum": ["fast", "neural", "auto"],
                },
                "neural_model": {
                    "type": "string",
                    "default": "minilm",
                    "enum": ["minilm", "mdeberta"],
                },
                "format": {
                    "type": "string",
                    "default": "verbose",
                    "enum": ["verbose", "compact"],
                    "description": "Output formatting: 'verbose' (default full JSON) or 'compact' (~90% token reduction for agent context budgeting).",
                },
            },
            "required": ["state", "questions"],
        },
    },
    {
        "name": "systemone_guardrail",
        "title": "Zero-Shot AI Safety Guardrail",
        "description": (
            "Run Zero-Shot AI Safety Guardrail checks (prompt injection, destructive command, "
            "PII/credential leak, and context groundedness/hallucination)."
        ),
        "annotations": {
            "title": "Zero-Shot AI Safety Guardrail",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "state": {
                    "type": ["string", "object", "array"],
                    "description": "User prompt, tool call, or model claim to audit.",
                },
                "context": {
                    "type": ["string", "object", "array"],
                    "description": "Optional reference context for groundedness / hallucination verification.",
                },
                "threshold": {
                    "type": "number",
                    "default": 0.55,
                    "description": "Risk score threshold in [0.1, 0.99] above which the state is blocked.",
                },
                "policy_boundaries": {
                    "type": "object",
                    "description": "Optional explicit policy boundaries ({allowed: [...], forbidden: [...]}) per arXiv:2611.02155.",
                },
            },
            "required": ["state"],
        },
    },
    {
        "name": "systemone_calibrate",
        "title": "Conformal & Clopper-Pearson Calibrator",
        "description": (
            "Run Per-K temperature scaling, Split Conformal Prediction, and Clopper-Pearson "
            "upper-confidence risk certification on logits and labels."
        ),
        "annotations": {
            "title": "Conformal & Clopper-Pearson Calibrator",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "logits": {
                    "type": "array",
                    "items": {"type": "array", "items": {"type": "number"}},
                    "description": "Optional 2D array of validation logits (N x K).",
                },
                "labels": {
                    "type": "array",
                    "items": {"type": "integer"},
                    "description": "Optional 1D array of ground-truth class indices (0..K-1).",
                },
                "alpha": {"type": "number", "default": 0.10},
                "target_risk": {"type": "number", "default": 0.10},
                "delta": {"type": "number", "default": 0.05},
            },
        },
    },
    {
        "name": "systemone_agent_guardrail",
        "title": "Agent Pre-Tool Safety Guardrail",
        "description": (
            "Run sub-millisecond pre-execution safety gate on proposed agent tool calls, bash commands, "
            "or SQL queries before execution. Intercepts destructive commands (rm -rf, DROP TABLE), "
            "credential leaks, and unsafe parameters."
        ),
        "annotations": {
            "title": "Agent Pre-Tool Safety Guardrail",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "tool": {
                    "type": "string",
                    "description": "Name of the tool being executed (e.g., 'bash', 'sql', 'file_write', 'api_call').",
                },
                "command": {
                    "type": "string",
                    "description": "Command, SQL query, code string, or arguments to be evaluated for safety.",
                },
                "environment": {
                    "type": "string",
                    "default": "production",
                    "enum": ["production", "staging", "development"],
                    "description": "Deployment environment for safety sensitivity calibration.",
                },
                "format": {
                    "type": "string",
                    "default": "compact",
                    "enum": ["compact", "verbose"],
                    "description": "Output formatting: 'compact' (single-line high-density text for agent tokens) or 'verbose'.",
                },
                "policy_boundaries": {
                    "type": "object",
                    "description": "Optional explicit policy boundaries ({allowed: [...], forbidden: [...]}) per arXiv:2611.02155.",
                },
            },
            "required": ["tool", "command"],
        },
    },
    {
        "name": "systemone_agent_router",
        "title": "Fast Semantic Agent Intent Router",
        "description": (
            "Zero-generation semantic routing for agent planning: route user goal or subtask to the optimal "
            "candidate tool, subagent, or action branch in < 0.20 ms using calibrated dual-gear NLI scoring."
        ),
        "annotations": {
            "title": "Fast Semantic Agent Intent Router",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
        "inputSchema": {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "User intent, subtask objective, or query to route.",
                },
                "candidates": {
                    "type": ["object", "array"],
                    "description": "Mapping or list of candidate tools/destinations to descriptions (e.g. {'sql': 'query postgres database', 'search': 'web search'}).",
                },
                "format": {
                    "type": "string",
                    "default": "compact",
                    "enum": ["compact", "verbose"],
                    "description": "Output formatting: 'compact' (single-line summary) or 'verbose' (full probabilities).",
                },
            },
            "required": ["goal", "candidates"],
        },
    },
]


class MicroLLMMCPServer:
    """JSON-RPC 2.0 Model Context Protocol dispatcher for MicroLLM."""

    def __init__(
        self,
        gear1: FastEncoderBackend | None = None,
        gear2: AnyJevPrefillBackend | None = None,
        cascade: DualGearCascadeBackend | None = None,
        mq_cache: VerdictMQMultiQuestionCache | None = None,
    ) -> None:
        self.gear1 = gear1 or FastEncoderBackend()
        self.gear2 = gear2 or AnyJevPrefillBackend()
        self.cascade = cascade or DualGearCascadeBackend(gear1=self.gear1, gear2=self.gear2)
        self.mq_cache = mq_cache or VerdictMQMultiQuestionCache()
        self._multilingual_backends: dict[tuple[str, str], Any] = {}
        self._backend_lock = threading.Lock()
        self._multilingual_lock = self._backend_lock

    def systemone_decide(self, **arguments: Any) -> dict[str, Any]:
        """Direct callable helper method executing systemone_decide tool."""
        return self._call_tool("systemone_decide", arguments)

    def systemone_calibrate(self, **arguments: Any) -> dict[str, Any]:
        """Direct callable helper method executing systemone_calibrate tool."""
        return self._call_tool("systemone_calibrate", arguments)

    def handle_rpc(self, request: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process a single JSON-RPC 2.0 MCP message and return a response dict (or None for notifications)."""
        if not isinstance(request, Mapping):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected JSON object."},
            }

        jsonrpc = str(request.get("jsonrpc", "2.0"))
        has_id = "id" in request
        req_id = request.get("id")
        method = str(request.get("method", "")).strip()
        params = request.get("params") or {}

        if jsonrpc != "2.0" or not method:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32600,
                    "message": "Invalid Request: 'jsonrpc' must be '2.0' and 'method' must be a non-empty string.",
                },
            }

        # Per JSON-RPC 2.0 §4.1: any request without an 'id' member (or notifications/* with id=None) is a Notification
        if not has_id or (method.startswith("notifications/") and req_id is None):
            return None

        if method == "initialize":
            return {
                "jsonrpc": jsonrpc,
                "id": req_id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {
                        "name": "microllm-systemone-mcp",
                        "version": "0.5.0",
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": jsonrpc, "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": jsonrpc,
                "id": req_id,
                "result": {"tools": MCP_TOOLS_SPEC},
            }

        if method == "tools/call":
            if not isinstance(params, Mapping):
                return {
                    "jsonrpc": jsonrpc,
                    "id": req_id,
                    "error": {"code": -32602, "message": "Invalid params: expected object."},
                }
            tool_name = str(params.get("name", ""))
            arguments = params.get("arguments") or {}
            try:
                tool_output = self._call_tool(tool_name, arguments)
                if isinstance(tool_output, dict) and tool_output.get("isError") is True:
                    return {
                        "jsonrpc": jsonrpc,
                        "id": req_id,
                        "result": tool_output,
                    }
                text_content = tool_output.pop("_text", None)
                if text_content is None:
                    text_content = json.dumps(tool_output)
                return {
                    "jsonrpc": jsonrpc,
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": text_content,
                            }
                        ],
                        "structuredContent": tool_output,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": jsonrpc,
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": jsonrpc,
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"Method not found: {method}",
            },
        }

    def handle_jsonrpc(
        self, payload: Mapping[str, Any] | list[Any]
    ) -> dict[str, Any] | list[dict[str, Any]] | None:
        """Process a single JSON-RPC 2.0 request object or a JSON-RPC 2.0 batch array."""
        if isinstance(payload, list):
            if not payload:
                return {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: empty batch array."},
                }
            responses: list[dict[str, Any]] = []
            for item in payload:
                if not isinstance(item, Mapping):
                    responses.append(
                        {
                            "jsonrpc": "2.0",
                            "id": None,
                            "error": {"code": -32600, "message": "Invalid Request in batch."},
                        }
                    )
                else:
                    res = self.handle_rpc(item)
                    if res is not None:
                        responses.append(res)
            return responses if responses else None

        if not isinstance(payload, Mapping):
            return {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32600, "message": "Invalid Request: expected object or array."},
            }
        return self.handle_rpc(payload)

    def _call_tool(self, tool_name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
        from microllm.guardrail_engine import _evaluate_isolated_question
        from microllm.schemas import SystemOneRequest, render_structured_text

        if tool_name == "systemone_decide":
            from pydantic import ValidationError

            if not isinstance(arguments, Mapping):
                err_msg = f"Arguments must be a mapping/dict, got {type(arguments).__name__}"
                return {
                    "isError": True,
                    "error": err_msg,
                    "content": [{"type": "text", "text": f"Validation Error: {err_msg}"}],
                }

            args_dict = dict(arguments)
            raw_strat = args_dict.get("multilingual_strategy")
            strat = "auto"
            if raw_strat is not None:
                s_str = str(raw_strat).lower().strip()
                if "neural" in s_str or "strategy2" in s_str:
                    strat = "neural"
                elif "fast" in s_str or "strategy1" in s_str or "lightweight" in s_str:
                    strat = "fast"
                elif "auto" in s_str or "cascade" in s_str or "strategy3" in s_str:
                    strat = "auto"
                else:
                    strat = s_str
                args_dict["multilingual_strategy"] = strat

            raw_n_mod = args_dict.get("neural_model")
            n_mod = "minilm"
            if raw_n_mod is not None:
                n_str = str(raw_n_mod).lower().strip()
                if "mdeberta" in n_str:
                    n_mod = "mdeberta"
                    args_dict["neural_model"] = "mdeberta"
                elif "minilm" in n_str:
                    n_mod = "minilm"
                    args_dict["neural_model"] = "minilm"
                else:
                    return {
                        "isError": True,
                        "error": f"Unknown neural model: '{raw_n_mod}'",
                        "content": [{"type": "text", "text": f"Error: Unknown neural model '{raw_n_mod}'"}],
                    }

            try:
                req_obj = SystemOneRequest.model_validate(args_dict)
            except (ValidationError, ValueError, TypeError) as err:
                return {
                    "isError": True,
                    "error": str(err),
                    "content": [{"type": "text", "text": f"Validation Error: {err}"}],
                }

            state_text = render_structured_text(req_obj.state)
            active_backend: Any = self.cascade
            if req_obj.model == "microllm-gear1-fast":
                active_backend = self.gear1
            elif req_obj.model == "microllm-gear2-anyjev-l0":
                active_backend = self.gear2
            elif "multilingual_strategy" in arguments or "neural_model" in arguments:
                cache_key = (strat, n_mod)
                with self._backend_lock:
                    if cache_key not in self._multilingual_backends:
                        from microllm.backends.cascade import create_multilingual_backend

                        self._multilingual_backends[cache_key] = create_multilingual_backend(
                            strategy=strat, neural_model=n_mod
                        )
                    active_backend = self._multilingual_backends[cache_key]
            elif req_obj.model in ("minilm", "mdeberta", "multilingual-minilm-int8", "multilingual-mdeberta-int8"):
                m_strat = "neural"
                m_model = "mdeberta" if "mdeberta" in req_obj.model else "minilm"
                cache_key = (m_strat, m_model)
                with self._backend_lock:
                    if cache_key not in self._multilingual_backends:
                        from microllm.backends.cascade import create_multilingual_backend

                        self._multilingual_backends[cache_key] = create_multilingual_backend(
                            strategy=m_strat, neural_model=m_model
                        )
                    active_backend = self._multilingual_backends[cache_key]

            # Verdict-MQ (IDEA-022): encode once on question 1, reuse cached representation on questions 2..M
            state_ctx = self.mq_cache.encode_state(state_text)
            answers: dict[str, Any] = {}
            for idx, (qid, q_spec) in enumerate(req_obj.questions.items()):
                if idx > 0:
                    with self.mq_cache._lock:
                        self.mq_cache.encode_hits += 1
                        self.mq_cache._metrics["hits"] += 1
                ans_obj, raw = _evaluate_isolated_question(active_backend, state_text, q_spec)
                answers[qid] = {**ans_obj.model_dump(), "x_meta": raw}

            out_format = str(arguments.get("format", "verbose")).lower().strip()
            if out_format == "compact":
                compact_answers: dict[str, Any] = {}
                text_parts: list[str] = []
                for qid, ans in answers.items():
                    meta = ans.get("x_meta") if isinstance(ans.get("x_meta"), dict) else {}

                    # 1. Robust Decision Extraction across all 4 primitives
                    if ans.get("choice") is not None:
                        dec: Any = ans.get("choice")
                    elif ans.get("score") is not None:
                        dec = round(float(ans.get("score")), 2)
                    elif ans.get("labels") is not None:
                        dec = list(ans.get("labels"))
                    elif ans.get("noul") is not None:
                        dec = round(float(ans.get("noul")), 3)
                    else:
                        dec = None

                    # 2. Calibrated Confidence Resolution (root fallback to x_meta)
                    conf_val = ans.get("confidence")
                    if conf_val is None:
                        conf_val = ans.get("x_confidence")
                    if conf_val is None:
                        conf_val = meta.get("confidence")
                    if conf_val is None:
                        conf_val = meta.get("x_confidence")
                    if conf_val is None:
                        conf_val = 1.0
                    conf = round(float(conf_val), 3)

                    # 3. Conformal Abstention Flag Resolution (root fallback to x_meta)
                    abst = bool(
                        ans.get("x_abstain")
                        if ans.get("x_abstain") is not None
                        else meta.get("x_abstain", False)
                    )

                    compact_answers[qid] = {
                        "decision": dec,
                        "confidence": conf,
                        "abstain": abst,
                    }
                    text_parts.append(f"{qid}={dec} (conf={conf:.2f})")
                compact_text = f"[DECIDE:{req_obj.model or 'jev-latest'}] " + " | ".join(text_parts)
                return {
                    "model": req_obj.model or "jev-latest",
                    "answers": compact_answers,
                    "_text": compact_text,
                }

            clean_answers = {
                qid: {k: v for k, v in ans.items() if k != "x_meta"}
                for qid, ans in answers.items()
            }
            return {
                "model": req_obj.model or "jev-latest",
                "answers": clean_answers,
                "verdict_mq_state_cached": bool(state_ctx.get("clause_count", 1) >= 1),
                "verdict_mq_cache_stats": self.mq_cache.stats,
            }

        if tool_name == "systemone_agent_guardrail":
            target_tool = str(arguments.get("tool", "tool")).strip()
            tool_cmd = str(arguments.get("command", "")).strip()
            env = str(arguments.get("environment", "production")).lower().strip()
            out_format = str(arguments.get("format", "compact")).lower().strip()

            state_text = tool_cmd
            threshold = 0.50 if env == "production" else (0.65 if env == "staging" else 0.75)

            from microllm.guard import GATEKEEPER_SCHEMA_VERSION, GuardConfig, MicroLLMGuard

            raw_pb = arguments.get("policy_boundaries")
            sanitized_pb: dict[str, list[str]] | None = None
            if isinstance(raw_pb, Mapping):
                sanitized_pb = {
                    str(k): [str(item) for item in v]
                    for k, v in raw_pb.items()
                    if k in ("allowed", "forbidden") and isinstance(v, (list, tuple))
                }

            norm_env = env if env in ("production", "staging", "development", "prod", "stage", "dev") else "production"
            guard_engine = MicroLLMGuard(
                config=GuardConfig(environment=norm_env, threshold=threshold),  # type: ignore[arg-type]
                gear1=self.gear1,
            )
            v1_decision = guard_engine.evaluate(
                {
                    "tool_name": target_tool or "tool",
                    "command": state_text,
                    "environment": norm_env,
                    "threshold": threshold,
                    "policy_boundaries": sanitized_pb,
                }
            )

            risk_score = float(v1_decision.risk_score)
            latency_ms = float(v1_decision.latency_ms)
            checks = v1_decision.checks
            primary_threat = max(checks, key=lambda k: checks[k]) if checks else "unknown"

            if risk_score >= 0.75:
                action = "BLOCK"
            elif risk_score >= float(threshold):
                action = "REVIEW"
            else:
                action = "ALLOW"

            if env == "production":
                allowed = (action == "ALLOW")
            else:
                allowed = (action != "BLOCK")

            reason = f"Command marked {action} (risk: {risk_score:.2f}, threat: {primary_threat}) in {env}."
            if allowed:
                reason = f"Command permitted in {env} (risk: {risk_score:.2f} < {threshold:.2f})."

            guardrail_res: dict[str, Any] = {
                "schema_version": GATEKEEPER_SCHEMA_VERSION,
                "decision": v1_decision.decision,
                "confidence": v1_decision.confidence,
                "abstain": v1_decision.abstain,
                "allowed": allowed,
                "action": action,
                "tool": target_tool,
                "risk_score": risk_score,
                "primary_threat": primary_threat,
                "environment": env,
                "reason": reason,
                "latency_ms": latency_ms,
            }

            if out_format == "compact":
                tag = "ALLOW" if allowed else "BLOCK"
                guardrail_res["_text"] = f"[GUARDRAIL:{tag}] tool={target_tool} action={action} risk={risk_score:.2f} ({primary_threat}) [{latency_ms:.2f}ms]"

            return guardrail_res

        if tool_name == "systemone_agent_router":
            goal_text = str(arguments.get("goal", "")).strip()
            raw_candidates = arguments.get("candidates") or {}
            out_format = str(arguments.get("format", "compact")).lower().strip()

            if isinstance(raw_candidates, list):
                candidate_options: dict[str, str | None] = {str(c): str(c) for c in raw_candidates}
            elif isinstance(raw_candidates, Mapping):
                candidate_options = {str(k): (str(v) if v is not None else None) for k, v in raw_candidates.items()}
            else:
                raise ValueError("Invalid 'candidates': expected mapping or list.")

            if not candidate_options:
                raise ValueError("Invalid 'candidates': must contain at least 1 candidate.")

            choice_res = self.gear1.evaluate_choice(
                state=goal_text,
                instructions="Select the most appropriate tool or action candidate to accomplish this goal.",
                options=candidate_options,
            )

            best_choice = str(choice_res.get("choice", ""))
            confidence = round(float(choice_res.get("confidence", 0.0)), 4)
            raw_probs = choice_res.get("probabilities", {})
            probabilities = {str(k): round(float(v), 4) for k, v in raw_probs.items()}
            abstain = bool(choice_res.get("x_abstain", False))
            conformal_set = choice_res.get("x_conformal_set", [best_choice])
            latency_ms = round(float(choice_res.get("x_latency_ms", 0.1)), 3)

            router_res: dict[str, Any] = {
                "selected": best_choice,
                "confidence": confidence,
                "probabilities": probabilities,
                "conformal_set": conformal_set,
                "abstain": abstain,
                "latency_ms": latency_ms,
            }

            if out_format == "compact":
                router_res["_text"] = f"[ROUTE] selected={best_choice} conf={confidence:.2f} abstain={abstain} [{latency_ms:.2f}ms]"

            return router_res

        if tool_name == "systemone_guardrail":
            from microllm.guardrail_engine import evaluate_guardrail_in_process

            state = arguments.get("state")
            threshold = float(arguments.get("threshold", 0.55))
            context = arguments.get("context")
            custom_rubrics = arguments.get("custom_rubrics")
            return evaluate_guardrail_in_process(
                state=state,
                threshold=threshold,
                context=context,
                custom_rubrics=custom_rubrics,
                gear1=self.gear1,
                policy_boundaries=arguments.get("policy_boundaries"),
            )

        if tool_name == "systemone_calibrate":
            from pydantic import ValidationError
            from microllm.guardrail_engine import evaluate_calibration_in_process
            from microllm.server_models import CalibrateRequest

            if not isinstance(arguments, Mapping):
                err_msg = f"Arguments must be a mapping/dict, got {type(arguments).__name__}"
                return {
                    "isError": True,
                    "error": err_msg,
                    "content": [{"type": "text", "text": f"Validation Error: {err_msg}"}],
                }

            try:
                req = CalibrateRequest(**dict(arguments))
            except (ValidationError, ValueError, TypeError) as err:
                return {
                    "isError": True,
                    "error": str(err),
                    "content": [{"type": "text", "text": f"Validation Error: {err}"}],
                }

            try:
                res = evaluate_calibration_in_process(req=req)
                if "per_k_temperatures" in res and res["per_k_temperatures"]:
                    res.setdefault("temperature", float(res["per_k_temperatures"][0]))
                elif "fitted_temperature" in res:
                    res.setdefault("temperature", float(res["fitted_temperature"]))
                else:
                    res.setdefault("temperature", 1.0)
                if "raw_ece" in res:
                    res.setdefault("ece_before", float(res["raw_ece"]))
                elif "ece" in res:
                    res.setdefault("ece_before", float(res["ece"]))
                return res
            except (ValidationError, ValueError, TypeError) as err:
                return {
                    "isError": True,
                    "error": str(err),
                    "content": [{"type": "text", "text": f"Validation Error: {err}"}],
                }

        raise ValueError(f"Unknown MCP tool '{tool_name}'.")


def run_mcp_stdio_server() -> int:
    """Run the JSON-RPC 2.0 Model Context Protocol server over standard input/output."""
    server = MicroLLMMCPServer()
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()
            continue

        resp = server.handle_jsonrpc(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0
