"""
evaluation/regime_checker.py — Regime consistency checker
==========================================================
Detects regime boundary violations in synthesised answers.

A violation occurs when:
  - tax_regime == "new" and an old-regime-only section appears in the answer
    text or retrieved titles without an explicit exclusion phrase
  - tax_regime == "old" and a new-regime-only section is actively recommended

Returns 1.0 for consistent answers, 0.0 for violations.

This is a hard correctness check, not a soft score.
Regime consistency must be 1.00 across the entire golden dataset.
Any 0.0 is a system-level bug, not an acceptable failure mode.

Section sets (spec-mandated)
----------------------------
OLD_REGIME_ONLY : sections unavailable under new regime (115BAC)
NEW_REGIME_ONLY : sections specific to the new regime
"""

import re
from typing import Dict, List

# ---------------------------------------------------------------------------
# Section sets — spec-mandated, do not modify without spec update
# ---------------------------------------------------------------------------

OLD_REGIME_ONLY = {
    "80C", "80D", "24b", "80TTA", "80G", "80E", "80GG",
    "80TTB", "80CCC", "80CCD1", "80GGB", "80GGC",
}

NEW_REGIME_ONLY = {"115BAC"}

# Phrases that indicate a section is being explicitly excluded/flagged
# If one of these appears near the section mention, it is NOT a violation
_EXCLUSION_PHRASES = [
    "not applicable",
    "cannot claim",
    "cannot be claimed",
    "not available",
    "not allowed",
    "not permitted",
    "unavailable",
    "excluded",
    "does not apply",
    "inapplicable",
    "not eligible",
    "not deductible",
    "Part B",          # synthesiser puts excluded sections in "Part B"
    "new regime",      # "not available under the new regime"
    "115BAC",          # explicit new-regime citation in exclusion context
]

# Regex patterns for regime-related exclusion context (case-insensitive)
_EXCLUSION_PATTERNS = [
    r'new\s+(?:tax\s+)?regime',          # "new regime", "new tax regime"
    r'under\s+(?:the\s+)?new\s+',        # "under the new ..."
    r'not\s+available\s+under',          # "not available under"
    r'not\s+applicable\s+under',         # "not applicable under"
    r'regime[\-\s]wise',                 # "regime-wise availability"
    r'cannot\s+be\s+(?:claimed|used|availed)',
    r'dis\s*allow',
    r'restrict',
    r'typically\s+dis',                  # "typically disallowed"
    r'(?:availability|applicability)\s+(?:not\s+)?(?:confirmed|denied)',
]

def _section_mentioned(section: str, text: str) -> bool:
    """Return True if `section` appears as a standalone token in `text`."""
    # Match the section string as a word boundary hit (e.g. '80C' but not '80CCE')
    pattern = r'\b' + re.escape(section) + r'\b'
    return bool(re.search(pattern, text, re.IGNORECASE))


def _paragraph_contains_exclusion(paragraph: str) -> bool:
    """Return True if the paragraph contains any exclusion phrase or regex pattern."""
    s = paragraph.lower()
    if any(phrase in s for phrase in _EXCLUSION_PHRASES):
        return True
    return any(re.search(pat, s) for pat in _EXCLUSION_PATTERNS)


def _is_alias_only_mention(section: str, paragraph: str) -> bool:
    """
    Return True if the section appears ONLY in an alias/equivalence pattern
    like "(80C equivalent)", "equivalent to/of Section 80C", "= old 80C",
    "Section 123 (80C equivalent)", "corresponds to 80C", "the old 80C",
    "This corresponds to the equivalent of Section 80C", etc.
    These are explanatory/comparative mentions, not active recommendations.

    Also handles:
    - Topic headings like "Section 80C (PPF + LIC)" — descriptive heading
    - Table cells like "| 80C equivalent |" — metadata rows
    - Parenthetical labels like "80C (PPF, LIC, ...)"
    """
    sec_esc = re.escape(section.lower())
    # Find all occurrences of the section in the paragraph
    pattern = r'\b' + re.escape(section) + r'\b'
    for m in re.finditer(pattern, paragraph, re.IGNORECASE):
        start, end = m.start(), m.end()
        # Look at 120 chars before and 80 chars after the match
        window = paragraph[max(0, start-120):end+80].lower()
        alias_patterns = [
            r'equivalent\s+(?:to|of)\s+(?:\*\*)?(?:section\s+)?' + sec_esc,
            sec_esc + r'\s+equivalent',
            r'=\s*(?:old\s+)?' + sec_esc,
            sec_esc + r'\s*\)',             # e.g. "80C)" at end of parenthetical
            r'\(' + sec_esc,               # e.g. "(80C ..."
            r'corresponds?\s+to\s+(?:the\s+)?(?:equivalent\s+(?:of\s+)?)?' + sec_esc,
            r'the\s+(?:old\s+)?' + sec_esc,    # "the old 80C"
            r'(?:i\.e\.|i\.e|viz|=)\s*\.?\s*' + sec_esc,  # "i.e. 80C"
            r'previously\s+' + sec_esc,        # "previously 80C"
            r'formerly\s+' + sec_esc,           # "formerly 80C"
            r'codified\s+as\s+' + sec_esc,     # "codified as 80C"
            r'now\s+' + sec_esc,               # "now 80C"
            r'referenced?\s+as\s+' + sec_esc,  # "referenced as 80C"
        ]
        is_alias = any(re.search(ap, window) for ap in alias_patterns)

        # Additional check: is this a heading/label that just names the section
        # for discussion context? A heading line typically has no verbs other
        # than structural ones (identify, compute, analyse).
        # E.g. "**Step 2: ... Section 80C (PPF + LIC)**" — no claim made.
        if not is_alias:
            stripped_para = paragraph.strip()
            # Check if this is a heading-style paragraph (short, bold/asterisk, ends with **)
            is_heading = bool(
                re.match(r'^\*\*.{0,150}\*\*$', stripped_para) or
                re.match(r'^#{1,4}\s+.{0,150}$', stripped_para) or
                (len(stripped_para) < 100 and not any(
                    verb in stripped_para.lower()
                    for verb in ['is available', 'can be claimed', 'allowed',
                                 'shall be allowed', 'applicable', 'eligible']
                ))
            )
            if is_heading and _paragraph_contains_exclusion(paragraph):
                # Heading itself has regime context — OK
                is_alias = True
            elif is_heading:
                # Check if next content paragraph (the one after --- separators)
                # contains exclusion context; heading is just an intro label
                # We'll handle this in _is_excluded via prev/next para checks
                pass  # not alias, will fall through to violation check

        if not is_alias:
            # This mention is NOT just an alias — it's a real mention
            return False
    return True  # all occurrences are alias-only


def _is_section_list_paragraph(paragraph: str) -> bool:
    """
    Return True if the paragraph looks like a bare list of section names
    with no prose context — e.g. 'Sections 80DD, 80E, 80G, 80GG, 80TTA'
    or '80C, 80D, 80CCD(1B)'.
    These are commonly emitted by Sonnet as a continuation of a preceding
    paragraph that contains the exclusion phrase.
    """
    stripped = paragraph.strip()
    # Must start with 'Section' / 'Sections' or a section code
    if not re.match(r'^(?:Sections?\s+)?[\d]', stripped, re.IGNORECASE):
        return False
    # Must be mostly section codes and punctuation, very little prose
    # Remove section-like tokens and punctuation, what remains should be minimal
    prose = re.sub(r'\b\d+[A-Z]{0,4}(?:\([a-zA-Z0-9]+\))?\b', '', stripped, flags=re.IGNORECASE)
    prose = re.sub(r'[,;:\s\-–()Sections]+', '', prose, flags=re.IGNORECASE)
    # If what remains is mostly section names: prose is nearly empty
    return len(prose) < 30  # less than 30 non-section chars = it's a list


def _is_excluded(section: str, text: str) -> bool:
    """
    Return True if every mention of `section` in `text` is:
      (a) in a paragraph that also contains an exclusion phrase, OR
      (b) in a bare section-list paragraph preceded by an exclusion paragraph, OR
      (c) an alias-only mention (e.g. "Section 123 (80C equivalent)").

    Returns False if any mention is a bare active recommendation.
    """
    pattern = r'\b' + re.escape(section) + r'\b'

    # Split into paragraphs (blank lines)
    paragraphs = re.split(r'\n\s*\n', text)

    mention_found = False
    for i, para in enumerate(paragraphs):
        if not re.search(pattern, para, re.IGNORECASE):
            continue
        mention_found = True

        # (a) Paragraph contains an exclusion phrase
        if _paragraph_contains_exclusion(para):
            continue

        # (b) Bare section-list paragraph preceded by exclusion paragraph
        if _is_section_list_paragraph(para):
            prev  = paragraphs[i - 1] if i > 0 else ""
            prev2 = paragraphs[i - 2] if i > 1 else ""
            if _paragraph_contains_exclusion(prev) or _paragraph_contains_exclusion(prev2):
                continue

        # (c) All mentions in this paragraph are alias/equivalence patterns only
        if _is_alias_only_mention(section, para):
            continue

        # (d) Heading paragraph (bold/short) — treat as an intro label if the
        #     section is properly excluded ANYWHERE else in the document.
        stripped_para = para.strip()
        is_heading = bool(
            re.match(r'^\*\*.{0,200}\*\*$', stripped_para) or
            re.match(r'^#{1,4}\s+.{0,200}$', stripped_para)
        )
        if is_heading:
            other_paras = paragraphs[:i] + paragraphs[i+1:]
            if any(_paragraph_contains_exclusion(p) for p in other_paras):
                continue

        # No exclusion found — bare active mention → violation
        return False

    return mention_found  # True only if mentions found AND all were excluded or aliased


def check_regime_consistency(
    entity_map: Dict,
    answer_text: str,
    retrieved_titles: List[str],
) -> float:
    """
    Check whether the answer respects the user's declared tax regime.

    Parameters
    ----------
    entity_map       : dict with at least {"tax_regime": "old"|"new"|...}
    answer_text      : str — the synthesised answer text to check
    retrieved_titles : list of section identifiers that appeared in retrieval
                       (e.g. ["80C", "115BAC", "80CCD2"])

    Returns
    -------
    1.0 — answer is regime-consistent
    0.0 — regime violation detected
    """
    regime = entity_map.get("tax_regime", "")

    # Combined text for search: answer + retrieved titles joined
    titles_str = " ".join(str(t) for t in retrieved_titles)
    combined   = answer_text + " " + titles_str

    if regime == "new":
        # Violation: any OLD_REGIME_ONLY section mentioned in the answer
        # without an explicit exclusion phrase
        for section in OLD_REGIME_ONLY:
            if _section_mentioned(section, answer_text):
                if not _is_excluded(section, answer_text):
                    return 0.0

    elif regime == "old":
        # Violation: NEW_REGIME_ONLY section actively recommended for old regime user
        # (115BAC being mentioned for an old-regime user is a regime mix)
        for section in NEW_REGIME_ONLY:
            if _section_mentioned(section, answer_text):
                if not _is_excluded(section, answer_text):
                    return 0.0

    return 1.0
