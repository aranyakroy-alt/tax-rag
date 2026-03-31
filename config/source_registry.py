"""
Source Registry — Income Tax RAG Corpus
========================================
Single source of truth for all document URLs.

MAINTENANCE RULE:
  When a new Finance Act or CBDT circular is released,
  add ONE entry here. Nothing else in the pipeline changes.

Priority levels:
  P1 — base corpus. Retrieval is broken without these.
  P2 — amendment layer. 7/10 golden situations need these.
  P3 — clarification layer. Specific notifications and circulars.

URL Strategy (updated March 2026):
  incometaxindia.gov.in migrated to Liferay CMS — all old /Documents/ and
  /communications/circular/ paths are dead. Use these stable alternatives:
    - egazette.gov.in/WriteReadData/<year>/<number>.pdf  (gazette-notified acts)
    - www.indiacode.nic.in/bitstream/<handle>/<seq>/file.pdf  (consolidated acts)
    - abcaus.in/wp-content/uploads/<yyyy>/<mm>/<filename>.pdf  (CBDT circulars)
    - www.incometax.gov.in/iec/foportal/sites/default/files/<yyyy-mm>/<file>.pdf

Context (March 2026):
  The Income Tax Act 1961 is repealed effective 01.04.2026.
  The Income Tax Act 2025 (No. 30 of 2025) takes effect from that date.
  FY 2025-26 golden dataset uses 1961 Act section numbers (80C, 115BAC etc.)
  because the 1961 Act governs that financial year in full.

Last verified: March 2026
"""

SOURCE_REGISTRY = [

    # -------------------------------------------------------------------------
    # P1 — BASE CORPUS
    # -------------------------------------------------------------------------
    {
        "id": "IT_ACT_2025",
        "label": "Income Tax Act 2025 — No. 30 of 2025 (effective 01.04.2026)",
        "url": "https://egazette.gov.in/WriteReadData/2025/265620.pdf",
        "priority": 1,
        "doc_type": "act",
        "fy_applicable": "2026-27",
        "is_base_act": True,
        "supersedes": ["IT_ACT_1961"],
        # Gazette-notified PDF. Confirmed live March 2026 (6.4 MB).
    },
    {
        "id": "IT_ACT_1961",
        "label": "Income Tax Act 1961 — consolidated text (governs FY 2025-26)",
        "url": "https://www.indiacode.nic.in/bitstream/123456789/2435/1/a1961-43.pdf",
        "priority": 1,
        "doc_type": "act",
        "fy_applicable": "2025-26",
        "is_base_act": True,
        "supersedes": [],
        # indiacode.nic.in official consolidated text. Confirmed live March 2026 (6.2 MB).
        # Sections 80C, 80CCD, 115BAC etc. referenced by FY 2025-26 golden dataset.
    },
    {
        "id": "IT_ACT_2024_NO2",
        "label": "Finance (No. 2) Act 2024 — No. 15 of 2024",
        "url": "https://egazette.gov.in/WriteReadData/2024/256436.pdf",
        "priority": 1,
        "doc_type": "finance_act",
        "fy_applicable": "2024-25",
        "is_base_act": False,
        "supersedes": [],
        # Gazette-notified Finance Act. Contains 2024 Budget changes:
        # 80CCD(2) at 14%, LTCG at 12.5%, new regime standard deduction ₹75K.
        # Confirmed live March 2026 (2.4 MB).
    },

    # -------------------------------------------------------------------------
    # P2 — AMENDMENT LAYER (critical for golden dataset situations)
    # -------------------------------------------------------------------------
    {
        "id": "IT_RULES_1962",
        "label": "Income Tax Rules 1962 — notified 2026 edition",
        "url": "https://www.incometaxindia.gov.in/documents/d/guest/en-notified-it-rules-2026-20-03-2026-pdf",
        "priority": 2,
        "doc_type": "rules",
        "fy_applicable": "2025-26",
        "is_base_act": False,
        "supersedes": [],
        # Liferay CDN slug — confirmed live March 2026 (application/pdf).
        "golden_dataset_relevance": ["GD_005"],
    },
    {
        "id": "CBDT_CIRCULAR_03_2025",
        "label": "CBDT Circular 3/2025 — TDS on Salaries FY 2024-25",
        "url": "https://abcaus.in/wp-content/uploads/2025/02/circular-no-03-2025.pdf",
        "priority": 2,
        "doc_type": "circular",
        "fy_applicable": "2024-25",
        "is_base_act": False,
        "supersedes": [],
        # abcaus.in wp-content upload — confirmed live March 2026 (3.5 MB).
        # Original circular: F.No.275/107/2024-IT(B) dated 20-Feb-2025.
        # Critical for GD_003 — new regime standard deduction and 80CCD(2) rates.
        "golden_dataset_relevance": ["GD_003"],
    },
]


# -------------------------------------------------------------------------
# Registry access helpers
# -------------------------------------------------------------------------

def get_by_priority(priority: int) -> list:
    """Return all sources at or below a given priority level."""
    return [s for s in SOURCE_REGISTRY if s["priority"] <= priority]


def get_base_acts() -> list:
    """Return only the base act documents."""
    return [s for s in SOURCE_REGISTRY if s["is_base_act"]]


def get_latest_act() -> dict:
    """Return the most recent version of the base Income Tax Act."""
    acts = [s for s in SOURCE_REGISTRY if s["doc_type"] == "act" and s["is_base_act"]]
    return sorted(acts, key=lambda x: x["fy_applicable"], reverse=True)[0]


def get_by_golden_relevance(gd_id: str) -> list:
    """Return all sources relevant to a specific golden dataset situation."""
    return [
        s for s in SOURCE_REGISTRY
        if gd_id in s.get("golden_dataset_relevance", [])
    ]


def get_all_ids() -> list:
    return [s["id"] for s in SOURCE_REGISTRY]
