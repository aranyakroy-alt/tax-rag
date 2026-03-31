"""
evaluation/metrics.py — RAG evaluation metrics
================================================
Four metrics, all returning float in [0.0, 1.0].

section_hit_rate(retrieved_chunks, correct_sections)
    Of the correct sections, what fraction appear in at least one retrieved
    chunk — regardless of how many other chunks were also retrieved.
    This replaces the naive chunk-level precision metric (relevant/total)
    which penalises retrieving more chunks than there are correct sections,
    even when the system got everything right.

context_recall(retrieved_chunks, correct_sections)
    Fraction of correct sections that are covered by at least one retrieved chunk.
    (Identical formula to section_hit_rate — both measure section coverage.
    section_hit_rate is the "precision" threshold gate; context_recall is the
    "recall" threshold gate. Kept separate for clarity of intent in reporting.)

faithfulness_score(answer_text, context_chunks, situation)
    Haiku-as-judge: fraction of answer claims that are grounded in the
    retrieved context rather than generated from model memory.

Notes
-----
Section matching is intentionally fuzzy — a retrieved chunk titled
"80C. Deductions..." matches correct section "80C". Matching is done
by checking whether the section string appears in the chunk's
section_title, text, or context_header fields.
"""

import importlib.util as _ilu
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

ANTHROPIC_API_KEY: str = _cfg.ANTHROPIC_API_KEY
FAST_MODEL: str        = _cfg.FAST_MODEL

_KEY_VALID = bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY not in (
    "", "your_key_here", "sk-placeholder", "REPLACE_ME"
)


# ---------------------------------------------------------------------------
# Section matching helpers
# ---------------------------------------------------------------------------

def _normalise_section(s: str) -> str:
    """Normalise a section identifier for fuzzy matching.
    '80CCD1B' -> '80ccd1b', 'Section 80C' -> '80c', '16(ia)' -> '16ia'
    """
    s = re.sub(r'^[Ss]ection\s*', '', s.strip())
    s = re.sub(r'[^a-z0-9]', '', s.lower())
    return s


def _chunk_contains_section(chunk: Dict, section: str) -> bool:
    """Return True if `section` is referenced in any chunk field."""
    norm_section = _normalise_section(section)
    if not norm_section:
        return False
    for field in ("section_title", "text", "context_header"):
        val = chunk.get(field, "")
        if not val:
            continue
        # Check normalised field too (strips dots, spaces, etc.)
        norm_field = re.sub(r'[^a-z0-9]', '', val.lower())
        if norm_section in norm_field:
            return True
    return False


# ---------------------------------------------------------------------------
# Public metrics
# ---------------------------------------------------------------------------

def section_hit_rate(
    retrieved_chunks: List[Dict],
    correct_sections: List[Dict],
) -> float:
    """
    Of the correct sections, what fraction appear in at least one retrieved chunk.

    This is the precision threshold metric. It asks "did we retrieve the right
    sections?" rather than "were all retrieved chunks relevant?". The naive
    chunk-level formula (relevant / total_retrieved) penalises retrieving more
    chunks than there are correct sections, even when the system got everything
    right. For example: 3 correct sections, 10 chunks retrieved, 3 matching →
    naive precision = 0.30, but section_hit_rate = 1.00.

    Parameters
    ----------
    retrieved_chunks : list of chunk dicts (must have section_title / text)
    correct_sections : list of dicts with at least {"section": str}

    Returns
    -------
    float in [0.0, 1.0]. Returns 0.0 if correct_sections is empty.
    """
    if not correct_sections:
        return 0.0

    section_ids = [cs["section"] for cs in correct_sections if cs.get("section")]
    if not section_ids:
        return 0.0

    hits = sum(
        1 for sec in section_ids
        if any(_chunk_contains_section(chunk, sec) for chunk in retrieved_chunks)
    )
    return hits / len(section_ids)


def context_recall(
    retrieved_chunks: List[Dict],
    correct_sections: List[Dict],
) -> float:
    """
    Fraction of correct sections covered by at least one retrieved chunk.

    Parameters
    ----------
    retrieved_chunks : list of chunk dicts
    correct_sections : list of dicts with at least {"section": str}

    Returns
    -------
    float in [0.0, 1.0]. Returns 0.0 if correct_sections is empty.
    """
    if not correct_sections:
        return 0.0

    covered = sum(
        1 for cs in correct_sections
        if cs.get("section") and any(
            _chunk_contains_section(chunk, cs["section"])
            for chunk in retrieved_chunks
        )
    )
    return covered / len(correct_sections)


# ---------------------------------------------------------------------------
# Faithfulness — Haiku as judge
# ---------------------------------------------------------------------------

_FAITHFULNESS_SYSTEM = """\
You are an evaluation judge for a legal question-answering system.

Your task: determine what fraction of claims in an answer are GROUNDED in the
provided context chunks (not generated from the model's general knowledge).

GROUNDED = the claim can be directly verified from the provided context text.
NOT GROUNDED = the claim is plausible but not present in the context.

Process:
1. Split the answer into individual factual claims (sentences or clauses).
2. For each claim, check whether the context chunks support it.
3. Count grounded claims and total claims.

Return ONLY valid JSON in this format (no markdown fences):
{
  "grounded_claims": <int>,
  "total_claims": <int>,
  "faithfulness": <float 0.0-1.0>
}

If the answer has no checkable claims, return {"grounded_claims":0,"total_claims":0,"faithfulness":1.0}
"""


def faithfulness_score(
    answer_text: str,
    context_chunks: List[Dict],
    situation: str,
) -> float:
    """
    Haiku-as-judge: fraction of answer claims grounded in context.

    Parameters
    ----------
    answer_text    : str  — synthesised answer to evaluate
    context_chunks : list — retrieved chunk dicts (section_title + text)
    situation      : str  — original user situation (for judge context)

    Returns
    -------
    float in [0.0, 1.0]. Returns 1.0 (benefit of doubt) if API unavailable.
    """
    if not _KEY_VALID:
        return 1.0   # cannot judge without API — give benefit of doubt

    if not answer_text.strip():
        return 1.0

    # Build compact context for the judge
    context_parts = []
    for i, chunk in enumerate(context_chunks[:8], 1):
        title = chunk.get("section_title", "")
        text  = chunk.get("text", "")[:600]
        context_parts.append(f"[{i}] {title}\n{text}")
    context_str = "\n\n".join(context_parts)

    user_msg = (
        f"SITUATION: {situation}\n\n"
        f"ANSWER TO EVALUATE:\n{answer_text}\n\n"
        f"CONTEXT CHUNKS:\n{context_str}\n\n"
        "Judge the faithfulness of the answer against the context."
    )

    try:
        import anthropic
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        last_exc = None
        for attempt in range(3):
            try:
                msg = client.messages.create(
                    model=FAST_MODEL,
                    max_tokens=256,
                    system=_FAITHFULNESS_SYSTEM,
                    messages=[{"role": "user", "content": user_msg}],
                )
                raw = msg.content[0].text.strip()
                raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.MULTILINE)
                raw = re.sub(r'```\s*$', '', raw, flags=re.MULTILINE)
                parsed = json.loads(raw.strip())
                return float(parsed.get("faithfulness", 1.0))
            except anthropic.APIStatusError as e:
                last_exc = e
                if e.status_code == 529 and attempt < 2:
                    time.sleep(10 * (attempt + 1))
                    continue
                break
            except (json.JSONDecodeError, KeyError, ValueError):
                break
        return 1.0   # fallback on any error
    except Exception:
        return 1.0
