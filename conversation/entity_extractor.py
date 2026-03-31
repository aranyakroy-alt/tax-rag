"""
conversation/entity_extractor.py — Dimension entity extractor
==============================================================
Calls Claude Haiku to parse a free-form situation description and return a
structured dict mapping every dimension key to either an explicit value from
valid_values or null.

Core contract
-------------
* Only extract what is **explicitly stated** in the text.
* Never infer, assume, or guess a value from context.
* If the user has not mentioned a dimension, return null for that key.
* Valid values must exactly match the valid_values list for each dimension
  (case-normalised to lowercase).

System prompt strategy
----------------------
The system prompt is built dynamically from DIMENSIONS so it stays in sync
with any future dimension changes.  It embeds:
  1. The rule: "explicit mention only — null otherwise".
  2. Per-dimension: key, question context, valid_values, extraction_hint.
  3. A worked negative example (vague input → all nulls) to anchor
     Haiku against over-inference.

Fallback
--------
When ANTHROPIC_API_KEY is missing / placeholder, a lightweight rule-based
fallback runs instead so the module is testable without a live API key.
The fallback is intentionally conservative: it only sets values it can
confirm with high-confidence keyword matching.

Output
------
dict with every DIMENSIONS key present. Values are strings from valid_values
or None.  Never raises — returns all-null dict on any error.
"""

import importlib.util as _ilu
import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
FAST_MODEL: str        = _cfg.FAST_MODEL

from conversation.dimensions import DIMENSIONS

# Sentinel — treat placeholder key as absent
_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)


# ---------------------------------------------------------------------------
# System prompt builder
# ---------------------------------------------------------------------------

def _build_system_prompt() -> str:
    lines = [
        "You are a structured entity extractor for an Indian income-tax assistant.",
        "",
        "## YOUR ONLY JOB",
        "Extract dimension values from the user's situation text.",
        "Return a single JSON object with EXACTLY these keys (no extras).",
        "",
        "## CRITICAL RULES — read carefully",
        '1. Only extract what is EXPLICITLY STATED in the text.',
        '2. NEVER infer, guess, or assume a value from context.',
        '3. If a dimension is not clearly mentioned → return null for that key.',
        '4. Values MUST come from the valid_values list for that dimension.',
        '   If the text implies something but does not state it, return null.',
        '5. "ambiguous" is a valid tax_regime value — use it only when the user',
        '   explicitly says they are undecided or asks which regime to choose.',
        '   If regime is simply not mentioned → null (not "ambiguous").',
        "",
        "## DIMENSIONS",
    ]

    for key, dim in DIMENSIONS.items():
        hint = dim.get("extraction_hint") or ""
        vv   = dim.get("valid_values")
        vv_str = json.dumps(vv) if vv else "free-form or null"
        lines.append(f"### {key}")
        lines.append(f"  valid_values : {vv_str}")
        if hint:
            lines.append(f"  extraction_hint: {hint}")
        lines.append("")

    lines += [
        "## NEGATIVE EXAMPLE (shows conservative null behaviour)",
        'Input: "I earn money and pay taxes."',
        "Output:",
        json.dumps({k: None for k in DIMENSIONS}, indent=2),
        "",
        "## ANOTHER NEGATIVE EXAMPLE (ambiguous situation — regime not stated)",
        'Input: "Freelance consultant, 40L digital receipts, no investments."',
        "Output (regime is NOT mentioned — must be null, not 'ambiguous'):",
        json.dumps(
            {k: ("freelance" if k == "income_type" else
                 "resident"  if k == "residential_status" else None)
             for k in DIMENSIONS},
            indent=2,
        ),
        "",
        "## OUTPUT FORMAT",
        "Respond with ONLY a valid JSON object. No explanation, no markdown fences.",
        "Every key from the DIMENSIONS list must be present.",
        "Missing or unknown keys are not allowed.",
    ]

    return "\n".join(lines)


_SYSTEM_PROMPT: str = _build_system_prompt()


# ---------------------------------------------------------------------------
# Haiku extractor
# ---------------------------------------------------------------------------

def _extract_via_haiku(text: str) -> dict:
    """Call Claude Haiku and parse the JSON response."""
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    message = client.messages.create(
        model=FAST_MODEL,
        max_tokens=512,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    raw = message.content[0].text.strip()

    # Strip markdown code fences if Haiku wraps them
    raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
    raw = re.sub(r'```\s*$', '', raw, flags=re.MULTILINE)

    return json.loads(raw.strip())


# ---------------------------------------------------------------------------
# Rule-based fallback (no API key)
# ---------------------------------------------------------------------------

_REGIME_OLD_KW = re.compile(
    r'\bold\s+regime\b|\bold\s+tax\s+regime\b|old\s+regime', re.I)
_REGIME_NEW_KW = re.compile(
    r'\bnew\s+regime\b|\bnew\s+tax\s+regime\b|115BAC|new\s+regime', re.I)
_REGIME_AMB_KW = re.compile(
    r'\bwhich\s+regime\b|should\s+I\s+(choose|pick|opt)\b|'
    r'old\s+or\s+new|considering\b.*regime', re.I)

_INCOME_MAP = [
    (re.compile(r'\bsalaried\b|\bsalary\b|\bCTC\b|\bForm\s*16\b', re.I), "salaried"),
    (re.compile(r'\bfreelance\b|\bconsulting\b|\bconsultant\b|\bprofessional\s+fees\b', re.I), "freelance"),
    (re.compile(r'\bbusiness\b|\bturnover\b|\bshop\b|\bretail\b', re.I), "business"),
    (re.compile(r'\bcapital\s+gain\b|\bmutual\s+fund\b|\bstocks?\b|\bequity\b|\bshares?\b', re.I), "capital_gains"),
    (re.compile(r'\bpension\b|\bFD\s+interest\b|\bfixed\s+deposit\b', re.I), "pensioner_or_other"),
]

_STATUS_MAP = [
    (re.compile(r'\bNRI\b|\bnon.resident\b|\babroad\b|\bDubai\b|\bUS\b|\bUK\b|\bSingapore\b', re.I), "nri"),
    (re.compile(r'\bRNOR\b|resident\s+but\s+not\s+ordinarily', re.I), "rnor"),
    (re.compile(r'\bdays?\s+in\s+India\b|\bdays?\s+of\s+stay\b', re.I), "nri_test"),
    (re.compile(r'\b(65|66|67|68|69|70|71|72|73|74|75|76|77|78|79)\s+years?\b|\bsenior\s+citizen\b', re.I),
     "resident_senior_citizen"),
    (re.compile(r'\bresident\b|\bIndia.based\b|\bIndia\s+resident\b', re.I), "resident"),
]


def _extract_fallback(text: str) -> dict:
    """
    Conservative rule-based extractor used when no API key is present.
    Only sets a value when a high-confidence keyword fires.
    """
    result = {k: None for k in DIMENSIONS}

    # tax_regime
    if _REGIME_OLD_KW.search(text):
        result["tax_regime"] = "old"
    elif _REGIME_NEW_KW.search(text):
        result["tax_regime"] = "new"
    elif _REGIME_AMB_KW.search(text):
        result["tax_regime"] = "ambiguous"
    # else → None (not mentioned)

    # income_type
    for pat, val in _INCOME_MAP:
        if pat.search(text):
            result["income_type"] = val
            break

    # residential_status — priority: specific > generic
    matched_status = None
    for pat, val in _STATUS_MAP:
        if pat.search(text):
            matched_status = val
            # Keep searching — more specific patterns come later and should win
            # but we break on the first match of nri/rnor/nri_test
            if val in ("nri", "rnor", "nri_test"):
                break
    if matched_status:
        result["residential_status"] = matched_status

    return result


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_entities(situation_text: str) -> dict:
    """
    Parse *situation_text* and return a dict mapping every DIMENSIONS key
    to an extracted value (string) or None.

    Uses Claude Haiku when ANTHROPIC_API_KEY is set and valid.
    Falls back to a conservative rule-based extractor otherwise.
    """
    # Ensure all keys are present in output regardless of path
    base = {k: None for k in DIMENSIONS}

    try:
        if _KEY_VALID:
            extracted = _extract_via_haiku(situation_text)
        else:
            extracted = _extract_fallback(situation_text)

        # Merge — only accept keys that are in DIMENSIONS
        for k in DIMENSIONS:
            val = extracted.get(k)
            if val is not None:
                # Normalise to lowercase string
                base[k] = str(val).lower().strip() if val != "null" else None
    except Exception:
        pass  # return all-null dict on any failure

    return base
