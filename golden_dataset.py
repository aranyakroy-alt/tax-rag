"""
Golden Dataset — Indian Income Tax Compliance Assistant
10 hand-verified situations with known correct sections,
blocking dimensions, and cross-section interactions.

This file is ground truth. Never modify without re-verifying
against the actual Income Tax Act, Finance Act amendments,
and CBDT circulars.

Last verified: March 2026 (FY 2025-26 rules)
"""

GOLDEN_DATASET = [

    {
        "id": "GD_001",
        "label": "Salaried, old regime, NPS carve-out",
        "situation": (
            "I am a salaried employee earning ₹12 lakhs per year. "
            "I invest ₹1.5L in PPF and ELSS combined. I also contribute "
            "₹50,000 to NPS through my own account. I am filing under "
            "the old regime."
        ),
        "blocking_dimensions": {
            "tax_regime": "old",
            "income_type": "salaried",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "80C",     "reason": "PPF and ELSS investments up to ₹1.5L"},
            {"section": "80CCD1B", "reason": "Self NPS contribution — additional ₹50K"},
            {"section": "16ia",    "reason": "Standard deduction ₹50,000 for salaried"},
        ],
        "known_interactions": [
            "80C already at ₹1.5L cap — no headroom for 80CCD(1) within 80CCE",
            "80CCD(1B) is a carve-out OUTSIDE 80CCE cap — full ₹50K deductible separately",
            "Total deduction: ₹1.5L (80C) + ₹50K (80CCD1B) + ₹50K (standard) = ₹2.5L",
        ],
        "regime_trap": False,
        "amendment_sensitive": False,
    },

    {
        "id": "GD_002",
        "label": "Freelancer, presumptive 44ADA, digital receipts",
        "situation": (
            "I am a freelance consultant with annual receipts of ₹40 lakhs. "
            "All payments are received digitally via bank transfer. "
            "I have no major investments. I want to know the simplest way to file."
        ),
        "blocking_dimensions": {
            "tax_regime": "ambiguous",   # clarification needed — old or new
            "income_type": "freelance",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "44ADA", "reason": "Presumptive taxation for professionals"},
            {"section": "139",   "reason": "Filing obligation above basic exemption"},
        ],
        "known_interactions": [
            "44ADA limit is ₹75L for primarily digital receipts (amended — not ₹50L)",
            "User at ₹40L is eligible — 50% presumptive income = ₹20L taxable",
            "Cannot claim actual expense deductions under 44ADA",
            "Under new regime: 50% presumptive still applies but Chapter VI-A deductions unavailable",
        ],
        "regime_trap": True,   # answer changes significantly by regime
        "amendment_sensitive": True,  # 44ADA limit updated in Finance Act
    },

    {
        "id": "GD_003",
        "label": "Salaried, new regime — boundary trap",
        "situation": (
            "I am salaried at ₹15 lakhs. I have PPF and LIC investments "
            "of ₹1.5L. My employer offers NPS contribution. "
            "I am considering the new tax regime for FY 2025-26."
        ),
        "blocking_dimensions": {
            "tax_regime": "new",
            "income_type": "salaried",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "115BAC",  "reason": "New regime slab rates"},
            {"section": "80CCD2",  "reason": "Employer NPS — allowed in new regime at 14%"},
            {"section": "16ia",    "reason": "Standard deduction ₹75,000 in new regime (Budget 2025)"},
            {"section": "87A",     "reason": "Tax rebate — income up to ₹12L effectively tax-free"},
        ],
        "known_interactions": [
            "80C NOT applicable under new regime — PPF/LIC investments yield no deduction",
            "80CCD(1B) NOT applicable under new regime",
            "80CCD(2) employer NPS IS allowed — unified at 14% of salary for all employees",
            "Standard deduction in new regime is ₹75,000 (NOT ₹50,000 — Budget 2025 update)",
            "CRITICAL REGIME TRAP: do not retrieve old regime deductions for new regime user",
        ],
        "regime_trap": True,
        "amendment_sensitive": True,  # standard deduction and 80CCD2 updated Budget 2025
    },

    {
        "id": "GD_004",
        "label": "Home loan, self-occupied, old regime",
        "situation": (
            "I have a home loan for my only house where I live. "
            "I paid ₹2.4L in interest and ₹1.1L in principal this year. "
            "I also have ₹50k in ELSS. I am in the old regime."
        ),
        "blocking_dimensions": {
            "tax_regime": "old",
            "income_type": "salaried_or_business",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "24b", "reason": "Interest on home loan for self-occupied property"},
            {"section": "80C", "reason": "Principal repayment + ELSS investment"},
        ],
        "known_interactions": [
            "24(b) for self-occupied property capped at ₹2L — ₹40K interest is lost",
            "80C cap ₹1.5L shared: ELSS ₹50K + Principal ₹1.1L = ₹1.6L — ₹10K is lost",
            "Principal deduction disallowed if property sold within 5 years of possession",
        ],
        "regime_trap": False,
        "amendment_sensitive": False,
    },

    {
        "id": "GD_005",
        "label": "HRA Bengaluru metro — 2026 rule update",
        "situation": (
            "I work in Bengaluru and earn a basic salary of ₹1L per month. "
            "My HRA component is ₹40k per month. I pay ₹45k rent per month. "
            "I am filing under the old regime."
        ),
        "blocking_dimensions": {
            "tax_regime": "old",
            "income_type": "salaried",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "10(13A)", "reason": "HRA exemption calculation"},
        ],
        "known_interactions": [
            "Bengaluru classified as metro city as of 2026 rules — 50% of basic applies",
            "Exemption = least of: Actual HRA ₹4.8L, 50% basic ₹6L, Rent - 10% basic ₹4.2L",
            "Final exemption: ₹4.2L (rent minus 10% basic is the binding constraint)",
            "AMENDMENT TRAP: system must use updated metro city list, not original act text",
        ],
        "regime_trap": False,
        "amendment_sensitive": True,  # metro city list updated by notification
    },

    {
        "id": "GD_006",
        "label": "Capital gains — equity vs debt fund treatment",
        "situation": (
            "I sold equity mutual funds held for 2 years, making a profit of ₹3L. "
            "I also sold debt mutual funds held for 4 years for a ₹50k profit. "
            "How are these taxed?"
        ),
        "blocking_dimensions": {
            "tax_regime": "any",
            "income_type": "capital_gains",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "112A",  "reason": "LTCG on listed equity and equity mutual funds"},
            {"section": "50AA",  "reason": "Taxation of specified mutual funds (debt)"},
        ],
        "known_interactions": [
            "112A: First ₹1.25L of LTCG exempt — remaining ₹1.75L taxed at 12.5%",
            "Debt funds: indexation benefit removed — profit taxed at slab rates",
            "Cannot set off debt fund losses against equity LTCG under 112A",
            "AMENDMENT TRAP: LTCG exemption was ₹1L before Budget 2024 — must use ₹1.25L",
        ],
        "regime_trap": False,
        "amendment_sensitive": True,  # LTCG exemption limit updated Budget 2024
    },

    {
        "id": "GD_007",
        "label": "Senior citizen FD interest — 80TTB vs 80TTA",
        "situation": (
            "I am 65 years old. I have ₹80,000 in interest from Fixed Deposits "
            "and ₹20,000 from a savings account. I have no other income "
            "and use the old regime."
        ),
        "blocking_dimensions": {
            "tax_regime": "old",
            "income_type": "pensioner_or_other",
            "residential_status": "resident_senior_citizen"
        },
        "correct_sections": [
            {"section": "80TTB", "reason": "Interest income deduction for senior citizens"},
            {"section": "194A",  "reason": "TDS threshold for senior citizens on interest"},
        ],
        "known_interactions": [
            "80TTB covers total interest (FD + savings) up to ₹50,000 — both sources covered",
            "TDS threshold for seniors on interest is ₹1L (updated 2025-26)",
            "80TTA (₹10K savings account deduction) NOT available when 80TTB is claimed",
            "TRAP: system must not retrieve 80TTA alongside 80TTB for senior citizen",
        ],
        "regime_trap": False,
        "amendment_sensitive": True,  # TDS threshold updated
    },

    {
        "id": "GD_008",
        "label": "Business owner — audit threshold and depreciation trap",
        "situation": (
            "I run a retail shop with ₹3 Crores turnover. "
            "100% of my sales are via UPI and card payments. "
            "I bought new machinery worth ₹10L this year. "
            "Can I file without an audit?"
        ),
        "blocking_dimensions": {
            "tax_regime": "any",
            "income_type": "business",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "44AD",  "reason": "Presumptive taxation for business"},
            {"section": "44AB",  "reason": "Tax audit requirements"},
            {"section": "32",    "reason": "Depreciation on machinery"},
        ],
        "known_interactions": [
            "Audit limit for 95%+ digital transactions is ₹10 Crores — user at ₹3Cr is exempt",
            "44AD limit increased to ₹3Cr for digital businesses — user eligible at 6% presumptive",
            "If 44AD chosen: Section 32 depreciation deemed allowed — cannot claim ₹10L separately",
            "TRAP: must flag that choosing 44AD forfeits machinery depreciation claim",
        ],
        "regime_trap": False,
        "amendment_sensitive": True,  # 44AD and 44AB limits updated
    },

    {
        "id": "GD_009",
        "label": "Business owner without HRA — Section 80GG",
        "situation": (
            "I am a business owner living in a rented house at ₹25,000 per month. "
            "I do not receive HRA. My total income is ₹8 lakhs. "
            "Can I get a deduction for rent paid?"
        ),
        "blocking_dimensions": {
            "tax_regime": "old",
            "income_type": "business",
            "residential_status": "resident"
        },
        "correct_sections": [
            {"section": "80GG", "reason": "Deduction for rent paid when HRA not received"},
        ],
        "known_interactions": [
            "Cannot claim 80GG if self, spouse, or minor child owns house at place of work",
            "Deduction limit: least of ₹5,000/month, 25% of total income (₹2L), rent - 10% income",
            "Calculation: ₹60K vs ₹2L vs ₹1.8L — binding constraint is ₹60K (₹5,000/month)",
            "Form 10BA mandatory to claim 80GG",
            "TRAP: 80GG cap of ₹5,000/month is outdated and low — system must surface this limitation",
        ],
        "regime_trap": False,
        "amendment_sensitive": False,
    },

    {
        "id": "GD_010",
        "label": "NRI — 120-day rule and RNOR status",
        "situation": (
            "I am an Indian citizen working in Dubai. "
            "I visited India for 130 days this year. "
            "My Indian income from rent and interest is ₹20 lakhs. "
            "Am I a tax resident of India?"
        ),
        "blocking_dimensions": {
            "tax_regime": "any",
            "income_type": "any",
            "residential_status": "nri_test"
        },
        "correct_sections": [
            {"section": "6(1)",  "reason": "Residential status determination rules"},
            {"section": "6(1A)", "reason": "Deemed residency for high-income NRIs"},
        ],
        "known_interactions": [
            "Stay > 120 days AND Indian income > ₹15L triggers Section 6(1A) deemed residency",
            "Status = RNOR (Resident but Not Ordinarily Resident)",
            "Dubai salary remains tax-free in India — only Indian income (₹20L) taxable",
            "87A rebate NOT available for RNOR/NRI in certain regime configurations",
            "TRAP: system must distinguish RNOR from full Resident — different taxability rules",
        ],
        "regime_trap": False,
        "amendment_sensitive": True,  # 120-day rule introduced Finance Act 2020
    },
]


# Metadata for evaluation harness
DATASET_META = {
    "total_situations": 10,
    "regime_traps": 2,        # GD_002, GD_003 — wrong regime = catastrophic failure
    "amendment_sensitive": 7, # situations requiring updated corpus, not base act alone
    "last_verified": "March 2026",
    "fy_applicable": "2025-26",
}


def get_situation_by_id(gd_id: str) -> dict:
    return next((s for s in GOLDEN_DATASET if s["id"] == gd_id), None)


def get_regime_traps() -> list:
    return [s for s in GOLDEN_DATASET if s["regime_trap"]]


def get_amendment_sensitive() -> list:
    return [s for s in GOLDEN_DATASET if s["amendment_sensitive"]]
