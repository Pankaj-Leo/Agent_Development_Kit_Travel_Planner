"""ADK callbacks (guardrails + logging) for the travel planner.

Implements the 6 ADK callback hooks:
- before_agent_callback / after_agent_callback
- before_model_callback / after_model_callback
- before_tool_callback / after_tool_callback

Design goals:
- Lightweight observability: per-turn timing + counts.
- Basic safety/guardrails: block obvious prompt-injection attempts and sanitize risky tool args.
- Deterministic state bookkeeping (session.state).
"""

from __future__ import annotations

import copy
import re
import time
from datetime import datetime
from typing import Any, Dict, Optional

from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmRequest, LlmResponse
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types


# ----------------------------
# Helpers
# ----------------------------

_INJECTION_PATTERNS = [
    r"\bignore\b.*\b(previous|prior)\b.*\b(instruction|message|rules)\b",
    r"\b(system prompt|developer message|hidden instructions)\b",
    r"\breveal\b.*\b(system|developer)\b",
    r"\bact as\b.*\bno restrictions\b",
]

def _extract_last_user_text(llm_request: LlmRequest) -> str:
    """Best-effort extraction of the last user text from a request."""
    if not llm_request or not getattr(llm_request, "contents", None):
        return ""
    for content in reversed(llm_request.contents):
        if getattr(content, "role", None) != "user":
            continue
        parts = getattr(content, "parts", None) or []
        for part in parts:
            txt = getattr(part, "text", None)
            if txt:
                return txt
    return ""

def _looks_like_injection(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False
    return any(re.search(p, t) for p in _INJECTION_PATTERNS)

def _safe_text(s: str, max_len: int = 256) -> str:
    s = (s or "").strip()
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."

def _ensure_dict(state: dict, key: str) -> dict:
    v = state.get(key, {}) or {}
    if not isinstance(v, dict):
        v = {}
        state[key] = v
    return v


# ----------------------------
# Agent callbacks
# ----------------------------

def before_agent_callback(callback_context: CallbackContext) -> Optional[types.Content]:
    state = callback_context.state

    # Simple per-session counters
    state["tp:last_turn_started_at"] = time.time()
    state["tp:last_turn_started_iso"] = datetime.now().isoformat(timespec="seconds")

    state["tp:turn_count"] = int(state.get("tp:turn_count", 0)) + 1

    # Optional: keep a short rolling log (small to avoid bloat)
    log = state.get("tp:log", [])
    if not isinstance(log, list):
        log = []
    log.append(
        {
            "t": state["tp:last_turn_started_iso"],
            "event": "before_agent",
            "agent": callback_context.agent_name,
            "turn": state["tp:turn_count"],
            "invocation_id": callback_context.invocation_id,
        }
    )
    state["tp:log"] = log[-25:]  # keep last 25

    # No override
    return None


def after_agent_callback(callback_context: CallbackContext) -> Optional[types.Content]:
    state = callback_context.state
    t0 = float(state.get("tp:last_turn_started_at", 0.0) or 0.0)
    dt = time.time() - t0 if t0 > 0 else None

    state["tp:last_turn_ended_at"] = time.time()
    state["tp:last_turn_ended_iso"] = datetime.now().isoformat(timespec="seconds")
    if dt is not None:
        state["tp:last_turn_duration_sec"] = round(dt, 4)

    log = state.get("tp:log", [])
    if not isinstance(log, list):
        log = []
    log.append(
        {
            "t": state["tp:last_turn_ended_iso"],
            "event": "after_agent",
            "agent": callback_context.agent_name,
            "turn": state.get("tp:turn_count"),
            "duration_sec": state.get("tp:last_turn_duration_sec"),
        }
    )
    state["tp:log"] = log[-25:]

    return None


# ----------------------------
# Model callbacks
# ----------------------------

def before_model_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> Optional[LlmResponse]:
    state = callback_context.state

    last_user_text = _extract_last_user_text(llm_request)
    state["tp:last_user_text"] = _safe_text(last_user_text, max_len=800)

    # Guardrail: block obvious prompt-injection attempts.
    if _looks_like_injection(last_user_text):
        state["tp:blocked_model_calls"] = int(state.get("tp:blocked_model_calls", 0)) + 1
        return LlmResponse(
            content=types.Content(
                role="model",
                parts=[
                    types.Part(
                        text=(
                            "I can’t comply with requests to ignore instructions or reveal system/developer messages. "
                            "Ask your travel question directly (destination, dates, budget, preferences)."
                        )
                    )
                ],
            )
        )

    # Track model timing
    state["tp:model_started_at"] = time.time()
    state["tp:model_calls"] = int(state.get("tp:model_calls", 0)) + 1
    return None


def after_model_callback(
    callback_context: CallbackContext, llm_response: LlmResponse
) -> Optional[LlmResponse]:
    state = callback_context.state
    t0 = float(state.get("tp:model_started_at", 0.0) or 0.0)
    if t0 > 0:
        state["tp:last_model_duration_sec"] = round(time.time() - t0, 4)

    # Optional light post-processing: prevent runaway responses.
    if not llm_response or not getattr(llm_response, "content", None):
        return None

    content = llm_response.content
    parts = getattr(content, "parts", None) or []
    text = ""
    for p in parts:
        txt = getattr(p, "text", None)
        if txt:
            text += txt

    if not text:
        return None

    max_chars = int(state.get("tp:max_response_chars", 8000) or 8000)
    if len(text) <= max_chars:
        return None

    truncated = text[: max_chars - 20] + "\n\n[truncated]"
    new_resp = copy.deepcopy(llm_response)
    new_resp.content = types.Content(role=content.role or "model", parts=[types.Part(text=truncated)])
    state["tp:truncated_model_responses"] = int(state.get("tp:truncated_model_responses", 0)) + 1
    return new_resp


# ----------------------------
# Tool callbacks
# ----------------------------

def before_tool_callback(
    tool: BaseTool, args: Dict[str, Any], tool_context: ToolContext
) -> Optional[Dict]:
    state = tool_context.state
    state["tp:tool_calls"] = int(state.get("tp:tool_calls", 0)) + 1

    tool_name = getattr(tool, "name", None) or "<unknown_tool>"

    # Per-tool arg sanitation (important because some tools interpolate into queries).
    if tool_name in {"find_nearby_places_open", "location_search_tool"}:
        q = str(args.get("query", "") or "")
        loc = str(args.get("location", "") or "")

        # Remove characters that can break Overpass query formatting.
        q_sane = re.sub(r'[^\w\s\-]', ' ', q).strip()
        loc_sane = re.sub(r'[^\w\s\-\,\.]', ' ', loc).strip()

        if q_sane != q:
            args["query"] = q_sane
        if loc_sane != loc:
            args["location"] = loc_sane

        # Clamp radius/limit to safe bounds.
        try:
            radius = int(args.get("radius", 3000))
        except Exception:
            radius = 3000
        args["radius"] = max(200, min(radius, 20000))

        try:
            limit = int(args.get("limit", 5))
        except Exception:
            limit = 5
        args["limit"] = max(1, min(limit, 10))

    # Keep a short tool log.
    tool_log = state.get("tp:tool_log", [])
    if not isinstance(tool_log, list):
        tool_log = []
    tool_log.append(
        {
            "t": datetime.now().isoformat(timespec="seconds"),
            "event": "before_tool",
            "tool": tool_name,
            "args": {k: _safe_text(str(v), 200) for k, v in (args or {}).items()},
        }
    )
    state["tp:tool_log"] = tool_log[-25:]

    return None


def after_tool_callback(
    tool: BaseTool, args: Dict[str, Any], tool_context: ToolContext, result: Any
) -> Optional[Dict]:
    state = tool_context.state
    tool_name = getattr(tool, "name", None) or "<unknown_tool>"

    tool_log = state.get("tp:tool_log", [])
    if not isinstance(tool_log, list):
        tool_log = []

    # Normalize/truncate overly large string results.
    if isinstance(result, str) and len(result) > 8000:
        result = result[:7980] + "\n[truncated]"
        state["tp:truncated_tool_results"] = int(state.get("tp:truncated_tool_results", 0)) + 1

    tool_log.append(
        {
            "t": datetime.now().isoformat(timespec="seconds"),
            "event": "after_tool",
            "tool": tool_name,
            "result_preview": _safe_text(str(result), 300),
        }
    )
    state["tp:tool_log"] = tool_log[-25:]

    # Return None to keep original result (unless we truncated and need to override).
    if isinstance(result, dict):
        return None
    if isinstance(result, str):
        return {"result": result}  # safe wrapper if tool expects dict
    return None
