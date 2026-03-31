"""
conversation/dimensions.py — Dimension registry for the clarity agent
======================================================================
Defines every dimension the conversation pipeline can track about a user's
tax situation.

Three categories:
  Blocking (3)     — must be known before any retrieval can proceed.
                     If any is None the clarity agent MUST ask.
  Important (4)    — change the answer materially; ask if triggered.
  Contextual (3)   — situational extras; picked up from context, never
                     asked pro-actively.

Each dimension entry has:
  blocking          bool
  question          str   — the exact question to ask the user
  valid_values      list  — accepted values (None = free-text / numeric)
  extraction_hint   str   — (blocking only) hint for entity extractor
  why_blocking      str   — (blocking only) why this cannot be deferred
  trigger_keywords  list  — (non-blocking only) words that activate
                            this dimension in the user's message

BLOCKING_PRIORITY defines the order in which blocking dims are checked.
"""

# ---------------------------------------------------------------------------
# Dimension registry
# ---------------------------------------------------------------------------

DIMENSIONS = {

    # -----------------------------------------------------------------------
    # Blocking dimensions (3)
    # -----------------------------------------------------------------------

    "tax_regime": {
        "blocking": True,
        "question": (
            "Are you filing under the old tax regime (with deductions like 80C, HRA) "
            "or the new tax regime (lower slab rates, fewer deductions)?"
        ),
        "valid_values": ["old", "new", "ambiguous"],
        "extraction_hint": (
            "Look for explicit mentions of 'old regime', 'new regime', '115BAC', "
            "'default regime'. 'Considering new regime' counts as 'new'. "
            "If the user has not stated a regime, return null — do not infer."
        ),
        "why_blocking": (
            "80C, HRA, and most Chapter VI-A deductions are unavailable under the "
            "new regime. Answering without knowing the regime risks giving the wrong "
            "set of sections entirely (the most common catastrophic error)."
        ),
    },

    "income_type": {
        "blocking": True,
        "question": (
            "What is your primary source of income — salaried employment, "
            "freelance/consulting, business, capital gains, pension, or something else?"
        ),
        "valid_values": [
            "salaried",
            "freelance",
            "business",
            "capital_gains",
            "pensioner_or_other",
            "salaried_or_business",
            "any",
        ],
        "extraction_hint": (
            "Look for: salary/CTC/Form 16 → 'salaried'; professional fees/consulting/"
            "freelance → 'freelance'; turnover/shop/business → 'business'; "
            "mutual fund sale/stocks/property sale → 'capital_gains'; "
            "pension/FD interest only → 'pensioner_or_other'. Null if unclear."
        ),
        "why_blocking": (
            "The applicable sections, presumptive taxation eligibility (44AD/44ADA), "
            "and deduction set are entirely different across income types. A capital "
            "gains question answered with salaried logic produces nonsense."
        ),
    },

    "residential_status": {
        "blocking": True,
        "question": (
            "Are you a resident Indian for tax purposes, an NRI (Non-Resident Indian), "
            "or are you unsure about your residential status this year?"
        ),
        "valid_values": [
            "resident",
            "resident_senior_citizen",
            "nri",
            "rnor",
            "nri_test",
            "any",
        ],
        "extraction_hint": (
            "Look for: 'resident'/'India-based' → 'resident'; age ≥ 60 + resident → "
            "'resident_senior_citizen'; 'NRI'/'non-resident'/'abroad'/'Dubai/US/UK' → "
            "check days: if days in India stated, use 'nri_test'; "
            "'RNOR' or Section 6(1A) context → 'rnor'. Null if not mentioned."
        ),
        "why_blocking": (
            "NRIs and RNORs have different taxability of foreign income, cannot claim "
            "87A rebate in some configurations, and face different TDS rules. "
            "Senior citizen status unlocks 80TTB instead of 80TTA and higher TDS thresholds."
        ),
    },

    # -----------------------------------------------------------------------
    # Important dimensions (4) — non-blocking
    # -----------------------------------------------------------------------

    "property_owned": {
        "blocking": False,
        "question": (
            "Do you own a house property? Is it self-occupied, let out, "
            "or do you have a home loan on it?"
        ),
        "valid_values": ["self_occupied", "let_out", "no_property", "multiple"],
        "trigger_keywords": [
            "home loan", "house", "property", "rent received", "self-occupied",
            "let out", "HRA", "24b", "principal repayment",
        ],
    },

    "employer_type": {
        "blocking": False,
        "question": (
            "Is your employer a government/public sector entity, or a private sector company?"
        ),
        "valid_values": ["government", "private", "self_employed", "psu"],
        "trigger_keywords": [
            "government job", "PSU", "central government", "state government",
            "NPS", "gratuity", "leave encashment", "employer NPS", "80CCD2",
        ],
    },

    "age_bracket": {
        "blocking": False,
        "question": (
            "What is your age? (This affects senior citizen thresholds and "
            "certain deduction limits.)"
        ),
        "valid_values": ["below_60", "60_to_79", "80_and_above"],
        "trigger_keywords": [
            "senior citizen", "age", "60 years", "65 years", "80TTB",
            "80TTA", "higher exemption", "super senior",
        ],
    },

    "business_turnover": {
        "blocking": False,
        "question": (
            "What is your approximate annual business turnover or gross receipts?"
        ),
        "valid_values": None,   # free-form numeric
        "trigger_keywords": [
            "turnover", "gross receipts", "sales", "44AD", "44ADA", "44AB",
            "audit", "presumptive", "business income",
        ],
    },

    # -----------------------------------------------------------------------
    # Contextual dimensions (3) — never asked pro-actively
    # -----------------------------------------------------------------------

    "nps_contribution": {
        "blocking": False,
        "question": (
            "Do you contribute to NPS — through your employer (80CCD(2)) "
            "or via your own account (80CCD(1B))?"
        ),
        "valid_values": ["employer", "self", "both", "none"],
        "trigger_keywords": [
            "NPS", "national pension", "80CCD", "pension scheme",
            "tier 1", "tier 2", "employer NPS contribution",
        ],
    },

    "let_out_property": {
        "blocking": False,
        "question": (
            "Is your property let out? What is the annual rent received "
            "and the municipal taxes paid?"
        ),
        "valid_values": None,   # free-form
        "trigger_keywords": [
            "let out", "rent income", "rental income", "tenant",
            "annual value", "municipal tax", "house property income",
        ],
    },

    "foreign_income": {
        "blocking": False,
        "question": (
            "Do you have any income arising outside India — salary, "
            "dividends, capital gains, or bank interest from abroad?"
        ),
        "valid_values": ["yes", "no"],
        "trigger_keywords": [
            "foreign income", "overseas", "salary abroad", "DTAA",
            "double taxation", "foreign dividends", "foreign bank",
            "remittance", "global income",
        ],
    },

    "has_hra": {
        "blocking": False,
        "question": (
            "Does your salary include a House Rent Allowance (HRA) component?"
        ),
        "valid_values": ["yes", "no"],
        "trigger_keywords": [
            "HRA", "house rent allowance", "rent paid", "10(13A)",
            "metro city", "exemption on rent",
        ],
    },
}

# ---------------------------------------------------------------------------
# Priority order for blocking dimension checks
# ---------------------------------------------------------------------------

BLOCKING_PRIORITY = ["tax_regime", "income_type", "residential_status"]
