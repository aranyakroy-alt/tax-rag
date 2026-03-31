# Indian Income Tax Compliance Assistant — Technical Write-up

## The Problem

Indian income tax law is not a single document. It is a living mesh of statutes —
the Income Tax Act 1961, the IT Act 2025, annual Finance Acts, 1,800+ Rules, and
CBDT circulars that amend earlier provisions without repealing them. A question as
simple as "what is my standard deduction?" has three different correct answers
depending on which year you are filing, which regime you chose, and whether you
are reading the base Act or the Budget 2025 amendment that superseded it.

The target user is a salaried employee or business owner who cannot afford a CA
for routine compliance questions. They need to know: *given my situation, what
does the law actually say applies to me?* Not general advice. Not a summary.
The exact provision, with the section number, grounded in current statutory text.

---

## Why Naive RAG Fails Here

A standard RAG system — chunk the PDF at fixed token intervals, embed with a
bi-encoder, retrieve top-k by cosine similarity, hand the chunks to an LLM —
breaks in at least four distinct ways on regulatory documents.

**First, chunking.** Fixed 512-token windows split legal clauses at arbitrary word
boundaries. Section 44AD (presumptive taxation for businesses) has its eligibility
condition, its turnover ceiling, and its digital-receipts exception across three
consecutive sub-clauses. Split mid-clause, neither fragment contains the full rule.
Measured: fixed-512 loses 25% recall versus structure-aware chunking on the three
business/property golden situations.

**Second, vocabulary.** A user asking about "home loan interest deduction" will not
naturally write "Section 24(b)" or "24. Deductions from income from house property."
Dense embedding similarity between the question and the section title is low.
BM25 on "24b" finds it immediately. Without a sparse retrieval component, exact
statutory cross-references are routinely missed.

**Third, citations.** The Income Tax Act is a graph, not a list. Section 80CCE
limits deductions under 80C, 80CCC, and 80CCD(1) to an aggregate of ₹1.5L — but
this constraint lives in 80CCE's text, not in 80C's. A system that retrieves
only the chunk closest to the query misses the limiting provision entirely.

**Fourth, amendments.** The base Act text and the current year's rules disagree
on several figures. The standard deduction for new-regime filers is ₹75,000 per
Budget 2025 — but the IT Act 1961 chunk still says ₹50,000. A system that treats
all corpus chunks as equally authoritative will cite the wrong number for a user
filing in FY 2025-26.

---

## Three Key Design Decisions

### 1 — Three-Level Legal Chunking

The ingestion pipeline splits at three levels of legal granularity rather than
at a fixed token count.

Level 1 splits at CHAPTER and section boundaries, keeping all sub-clauses
(1), (2), (3) attached to their parent section. This preserves the unit of law.
Level 2 splits any Level 1 chunk larger than 300 tokens at clause boundaries —
"Provided that", "Explanation", roman numeral sub-items. Legal logic stays intact.
Level 3 hard-splits anything still above 600 tokens at sentence boundaries.
A final merge pass absorbs fragments below 80 tokens into their successor.

The 600-token ceiling is not arbitrary. It keeps every chunk inside the context
window of both embedding models in the experiment suite (MiniLM at 256 tokens,
mpnet at 512 tokens). Structure-aware chunking without the Level 3 cap produces
chunks up to 18,990 tokens that the embedding function silently truncates —
section titles survive but clause-level detail (the ₹10 crore audit exemption
for digital businesses, the 80CCD(1B) carve-out outside the 80CCE cap) disappears
from the vector. The three-level pipeline is the only strategy that is both
recall-complete and embedding-window safe.

### 2 — Hybrid Retrieval with Query Decomposition

Each user query is decomposed by Claude Haiku into three to five sub-queries,
typed as either tangible (single-section lookup) or intangible (cross-section
reasoning). Tangible sub-queries carry explicit section hints when the situation
text contains identifiable signals. These feed into a hybrid retrieval layer that
runs both ChromaDB dense retrieval and BM25 sparse retrieval, merges the ranked
lists with Reciprocal Rank Fusion, and then applies a cross-encoder reranker
(ms-marco-MiniLM-L-6-v2) against the original situation text.

The decomposition step matters because a situation like GD_003 — salaried user
considering the new tax regime, mentioning PPF, LIC, and NPS in the same sentence
— requires retrieving Section 115BAC (new regime slabs), Section 80CCD(2) (employer
NPS, allowed in new regime), and Section 16(ia) (standard deduction, updated to
₹75,000). No single query vector retrieves all three. BM25 catches the exact
section-number references that dense similarity misses on short statutory titles.

### 3 — Citation Graph Traversal

During ingestion, a regex pass over every chunk extracts all outbound statutory
references ("under section 80C", "as referred to in section 44AB") and resolves
them to chunk IDs using normalised BM25 matching. A reverse pass adds bidirectional
edges so that 80CCE's forward citation to 80C causes 80C's node to carry a reverse
edge to 80CCE. The result is a 5,527-node citation graph with 85.5% resolution rate.

At query time, after hybrid retrieval returns a seed set, a multi-source BFS
traverses up to two hops from each seed, adding cited-but-not-retrieved chunks
to the candidate pool. This is what surfaces the 80CCE aggregate cap when a user
asks about 80C, and what surfaces CBDT Circular 3/2025 amendment context when
the Finance Act amendment block cites the original provision.

---

## Evaluation Results

The system was evaluated against a 25-question golden dataset covering ten distinct
taxpayer situations across both regimes, verified against the current Income Tax
Act, Finance Act 2024 No. 2, and CBDT Circular 3/2025. Four metrics, all measured
on real pipeline output with no post-hoc adjustment.

| Metric | Score | Threshold |
|---|---|---|
| Section hit rate | **0.84** | ≥ 0.75 |
| Context recall | **0.84** | ≥ 0.80 |
| Faithfulness | **1.00** | ≥ 0.85 |
| Regime consistency | **1.00** | == 1.00 |

Faithfulness (Haiku-as-judge: what fraction of answer claims are grounded in
retrieved context) reached 1.00 across all ten situations. The system does not
fabricate provisions. Regime consistency — the hardest gate, requiring that no
old-regime-only deduction appears as applicable for a new-regime user — also
reached 1.00. The GD_003 new-regime boundary trap, which mentions PPF and LIC
investments in the same breath as "new tax regime", passed cleanly.

---

## Two Quantified Experiment Outcomes

**Chunking ablation (Exp 2):** Three chunking strategies were compared on
GD_001, GD_004, and GD_008 using dense-only retrieval to isolate the chunking
effect. Fixed 512-token naive chunking scored a macro recall of 0.33. The full
three-level pipeline scored 0.44 — a **25% recall improvement** that matches the
specification's predicted 15–25% loss for naive chunking on long regulatory
sections. The structure-aware L1-only strategy matched the pipeline's recall score
but produced chunks up to 18,990 tokens, making it unsafe for deployment. The full
pipeline is the only design that achieves both outcomes simultaneously.

**Reranker impact (Exp 3):** GD_003 was run with and without the cross-encoder
reranker. Regime consistency was 1.00 in both conditions — confirming that regime
gating is a prompt architecture problem solved at the synthesis layer, not a
retrieval problem. The measurable difference was in chunk composition: without
the reranker, 5 of the top-10 chunks were old-regime deduction sections (80C,
80CCA, 80CCD) surfaced by BM25 similarity to "PPF" and "LIC". With the reranker,
only 1 old-regime section survived. More concretely: the reranker promoted the
CBDT Circular 3/2025 chunk over the IT Act 1961 chunk for the standard deduction
query, producing the correct FY 2025-26 figure of **₹75,000** rather than the
pre-amendment ₹50,000. The cross-encoder's primary role in this system is temporal
relevance filtering — surfacing current amendments over base Act text when the
situation specifies a current financial year.
