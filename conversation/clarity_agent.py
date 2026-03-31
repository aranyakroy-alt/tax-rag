"""
conversation/clarity_agent.py — Clarity agent for dimension gap resolution
===========================================================================
Given the current entity map, situation text, and turn count, decides
whether to ask a clarifying question or proceed to retrieval.

Function
--------
get_next_action(entity_map, situation_text, turn_count, asked_dims=None)
    → {"action": "clarify", "dimension": str, "question": str}
    | {"action": "proceed"}

Decision order (CRITICAL — must be this exact order)
------------------------------------------------------
1. Turn cap — if turn_count >= MAX_TURNS, return proceed immediately.
   No LLM call, no blocking check. Hard gate.
2. Blocking dimensions — iterate BLOCKING_PRIORITY in order.
   First dim whose value is None in entity_map triggers a clarify action.
   Skip dims already in asked_dims.
3. HyDE gap detection — call Haiku to generate a hypothetical answer
   sketch for the situation. Haiku lists which non-blocking dimensions
   it had to assume. If any assumed dim is not yet in entity_map, ask
   the most important one (highest priority in DIMENSIONS order).
   Skip dims already in asked_dims.
4. No gaps found → return proceed.

HyDE prompt strategy
--------------------
Haiku is given the situation text + current entity map and asked:
"Write a brief hypothetical answer. Then list every dimension value
you had to ASSUME that was not explicitly stated."
We parse the assumed-dims list and surface the first unresolved one.

Hard cap
--------
MAX_TURNS = 3 (from config MAX_CLARIFICATION_TURNS or default 3).
At turn_count == 3, always proceed — user has had enough clarification.
"""

import importlib.util as _ilu
import json
import re
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
FAST_MODEL: str        = _cfg.FAST_MODEL
MAX_TURNS: int         = int(getattr(_cfg, "MAX_CLARIFICATION_TURNS", 3))

from conversation.dimensions import DIMENSIONS, BLOCKING_PRIORITY

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)

# ---------------------------------------------------------------------------
# HyDE gap detection via Haiku
# ---------------------------------------------------------------------------

_HYDE_SYSTEM = """\
You are an assistant helping identify missing information in an Indian income-tax query.

Given a user situation and a partial entity map, you will:
1. Write a 2-3 sentence hypothetical answer sketch (what the answer WOULD say if
   you had full information).
2. List every dimension you had to ASSUME that was not explicitly present in the
   entity map (only non-blocking dimensions — blocking ones are handled separately).

Respond in this exact JSON format:
{
  "sketch": "<2-3 sentence hypothetical answer>",
  "assumed_dims": ["dim_key_1", "dim_key_2"]
}

Only list dimension keys from this set (non-blocking only):
property_owned, employer_type, age_bracket, business_turnover,
nps_contribution, let_out_property, foreign_income, has_hra

If no non-blocking assumptions were needed, return "assumed_dims": [].
Respond with ONLY valid JSON. No markdown fences.
"""


def _hyde_gap_detect(situation_text: str, entity_map: dict) -> list:
    """
    Call Haiku to find non-blocking dimension gaps.
    Returns a list of dimension keys that Haiku had to assume.
    Falls back to [] on any error or missing API key.
    """
    if not _KEY_VALID:
        return []

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

        # Build a concise snapshot of what we already know
        known = {k: v for k, v in entity_map.items() if v is not None}
        user_msg = (
            f"Situation: {situation_text}\n\n"
            f"Known dimensions: {json.dumps(known)}\n\n"
            "Now write the hypothetical answer sketch and list assumed dimensions."
        )

        msg = client.messages.create(
            model=FAST_MODEL,
            max_tokens=256,
            system=_HYDE_SYSTEM,
            messages=[{"role": "user", "content": user_msg}],
        )
        raw = msg.content[0].text.strip()
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
        raw = re.sub(r'```\s*$', '', raw, flags=re.MULTILINE)
        parsed = json.loads(raw.strip())
        return parsed.get("assumed_dims", [])
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_next_action(
    entity_map: dict,
    situation_text: str,
    turn_count: int,
    asked_dims: Optional[list] = None,
) -> dict:
    """
    Decide whether to clarify or proceed.

    Parameters
    ----------
    entity_map      : {dimension_key: value_or_None}  — current extraction
    situation_text  : raw user situation string
    turn_count      : number of clarification turns already taken (0-based)
    asked_dims      : list of dimension keys already asked this session

    Returns
    -------
    {"action": "clarify", "dimension": str, "question": str}
    or
    {"action": "proceed"}
    """
    if asked_dims is None:
        asked_dims = []

    asked_set = set(asked_dims)

    # ------------------------------------------------------------------
    # 1. Hard turn cap — ALWAYS first, no exceptions
    # ------------------------------------------------------------------
    if turn_count >= MAX_TURNS:
        return {"action": "proceed"}

    # ------------------------------------------------------------------
    # 2. Blocking dimension check — in BLOCKING_PRIORITY order
    # ------------------------------------------------------------------
    for dim in BLOCKING_PRIORITY:
        if dim in asked_set:
            continue
        val = entity_map.get(dim)
        if val is None:
            return {
                "action":    "clarify",
                "dimension": dim,
                "question":  DIMENSIONS[dim]["question"],
            }

    # ------------------------------------------------------------------
    # 3. HyDE non-blocking gap detection
    # ------------------------------------------------------------------
    assumed = _hyde_gap_detect(situation_text, entity_map)

    # Filter: only unresolved, non-blocking, not yet asked, in DIMENSIONS,
    # AND at least one trigger_keyword present in the situation text.
    # This prevents HyDE from asking about dims that have no signal in the text.
    situation_lower = situation_text.lower()
    non_blocking_order = [
        k for k in DIMENSIONS
        if not DIMENSIONS[k]["blocking"]
    ]
    for dim in non_blocking_order:
        if dim not in assumed:
            continue
        if dim in asked_set:
            continue
        if entity_map.get(dim) is not None:
            continue
        # Only ask if a trigger keyword is present in the situation text
        keywords = DIMENSIONS[dim].get("trigger_keywords", [])
        if not any(kw.lower() in situation_lower for kw in keywords):
            continue
        return {
            "action":    "clarify",
            "dimension": dim,
            "question":  DIMENSIONS[dim]["question"],
        }

    # ------------------------------------------------------------------
    # 4. No gaps — proceed
    # ------------------------------------------------------------------
    return {"action": "proceed"}
