import sys, re; sys.path.insert(0,'.')
from evaluation.regime_checker import _section_mentioned, _is_excluded, _EXCLUSION_PHRASES

text = (
    "Part B — Inapplicable Sections\n"
    "The following sections are not applicable under the new tax regime and therefore cannot be claimed:\n\n"
    "1. Section 80C — Not applicable under the new regime. PPF contributions and LIC premium payments of ₹1,50,000 "
    "that the user has made would ordinarily qualify under Section 80C (which covers eligible investments such as PPF "
    "and life insurance premiums). However, since the user has opted for the new regime under Section 115BAC, the "
    "deduction under Section 80C is not available. The ₹1.5 lakh invested in PPF and LIC provides no tax deduction "
    "benefit under the new regime."
)

print('80C mentioned:', _section_mentioned('80C', text))
print('80C excluded:', _is_excluded('80C', text))

sentences = re.split(r'(?<=[.!?])\s+', text)
print(f'Number of sentences: {len(sentences)}')
for i, s in enumerate(sentences):
    if '80C' in s:
        has_excl = any(p in s.lower() for p in _EXCLUSION_PHRASES)
        print(f'Sentence {i}: has_excl={has_excl}')
        print(f'  {repr(s[:200])}')
