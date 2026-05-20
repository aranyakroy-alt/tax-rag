# Tax RAG

A production-grade Retrieval-Augmented Generation system for Indian income tax queries — covering FY 2025-26 rules across old and new tax regimes.

## Overview

Tax RAG uses a **hypothesis-first pipeline** that generates retrieval hypotheses before searching, verifies answers against cited sections, and flags epistemic confidence. It combines dual-encoder dense retrieval with BM25 sparse retrieval, citation graph traversal, and cross-encoder reranking.

```
User query
    │
    ▼
Hypothesis Generator  ─── generates expected sections + HyDE queries
    │
    ▼
Dual-Encoder Retrieval ── MiniLM (384-dim) + BGE-Large (1024-dim) + BM25
    │
    ▼
Citation Graph BFS ──────── follows outbound citation edges; expands
    │                        structural CHAPTER headers → sequential sections
    ▼
Cross-Encoder Reranker ──── ms-marco-MiniLM-L-6-v2; header penalty applied
    │
    ▼
Hypothesis Verifier ─────── checks retrieved chunks against expected sections
    │                        → verified / weak_match / unvalidated
    ▼
Second-Pass Retriever ───── fires only for unverified sections (targeted re-query)
    │
    ▼
Synthesis (Claude) ──────── answer with epistemic annotations per citation
```

## Corpus

| Source | Chunks |
|---|---|
| Income Tax Act 1961 | 2,140 |
| Income Tax Rules 1962 | 2,293 |
| Income Tax Act 2025 (recodified) | 883 |
| Finance Act 2024 No. 2 | 174 |
| CBDT Circulars | 37 |
| **Total** | **5,527** |

## Tech Stack

- **Backend**: FastAPI + Python 3.11
- **LLM**: Claude (Haiku for fast tasks, Sonnet for synthesis)
- **Dense retrieval**: ChromaDB with `all-MiniLM-L6-v2` (384-dim) and `BAAI/bge-large-en-v1.5` (1024-dim)
- **Sparse retrieval**: BM25 via `rank_bm25`
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Frontend**: React + TypeScript

## Project Structure

```
├── api/                    # FastAPI app (streaming + sync endpoints)
├── corpus/                 # Chunk store and index loaders
├── retrieval/
│   ├── hypothesis_generator.py   # HyDE + section hint generation
│   ├── hypothesis_verifier.py    # Post-retrieval section verification
│   ├── second_pass_retriever.py  # Targeted re-query for missing sections
│   ├── graph_traverser.py        # Citation BFS + header expansion
│   ├── reranker.py               # MaxSim cross-encoder reranker
│   ├── hybrid_retriever.py       # Dual-encoder + BM25 fusion
│   └── bm25_retriever.py
├── reasoning/
│   ├── reasoning_agent.py        # Multi-turn conversation agent
│   └── tangible_synth.py         # Synthesis with epistemic output
├── experiments/
│   ├── benchmark_all.py          # Config A–E recall benchmarks
│   └── benchmark_results.md
├── frontend/               # React UI with pipeline trace viewer
├── trace_pipeline.py       # CLI pipeline debugger with step-by-step output
├── golden_dataset.py       # 10 golden QA pairs for benchmarking
└── config.py
```

## Setup

### Prerequisites

- Python 3.11+
- Node.js 18+
- Anthropic API key

### Backend

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt

cp env.template .env
# Add your ANTHROPIC_API_KEY to .env

uvicorn api.main:app --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm start
```

Open [http://localhost:3000](http://localhost:3000).

### Build indexes

Place raw corpus PDFs in `corpus/raw/` and run the ingestion pipeline per `SETUP.md` (not tracked in git).

## Benchmark Results

Config E (hypothesis-first) vs baselines on 10 golden QA pairs:

| Config | Description | Macro Recall |
|---|---|---|
| A | BM25 only | 0.2833 |
| B | MiniLM dense | 0.3167 |
| C | BGE-Large dense | 0.3500 |
| D | Dual-encoder (MiniLM + BGE) | 0.3500 |
| **E** | **Hypothesis-first + dual-encoder** | **0.6083** |

## Key Design Decisions

**Hypothesis-first retrieval**: The pipeline generates a draft answer hypothesis and expected section hints before querying. This shapes retrieval queries toward legal section identifiers rather than surface-level keywords.

**Structural header suppression**: CHAPTER/PART header chunks (e.g. "CHAPTER VIA DEDUCTIONS") semantically match deduction queries but contain no actionable content. These are detected and their sequential neighbours (actual sections) are added to the candidate pool. A `HEADER_PENALTY = 3.0` is also applied in the reranker.

**Citation graph traversal**: After retrieval, BFS follows outbound citation edges to discover related sections not surfaced by embedding similarity alone.

**Epistemic annotations**: Each citation in the final answer is tagged as `verified`, `weak_match`, or `unvalidated` based on whether the retrieved chunk text contains the expected section identifier.

## Branches

- `main` — stable dual-encoder pipeline (Config D)
- `exp/hypothesis-first` — hypothesis-first pipeline with all retrieval improvements (Config E)
