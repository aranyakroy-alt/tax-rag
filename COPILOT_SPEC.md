# Indian Income Tax Compliance Assistant — Copilot Build Spec

---

## How to use this spec

This file is your complete build contract. Read it fully before writing
any code. Every step has three parts:

1. **IMPLEMENT** — what to build and exactly how
2. **VERIFY** — the test command to run and what must pass
3. **GATE** — do not move to the next step until VERIFY passes

Copilot must follow this sequence strictly. No step is optional. No
gate can be skipped. If a verify fails, fix the current step before
proceeding. This discipline is what separates a working system from
a demo that breaks on real queries.

---

## What this system is

A production-grade RAG system that answers situation-aware Indian income
tax queries. A user describes their financial situation in plain language.
The system understands their context, identifies what clarification is
needed, retrieves the exact regulatory provisions that apply, and returns
a grounded answer with section citations.

This is NOT a tutorial RAG. Every design decision has a documented failure
mode it prevents. Every component is testable in isolation.

Target user: Business owners and salaried individuals navigating Indian
income tax without a CA.

Core job: "Given my situation, what does the Income Tax Act say applies
to me?" — grounded interpretation with citations, not advice.

---

## Stack — cheap, local, measurable

```
Embeddings    sentence-transformers all-MiniLM-L6-v2
              FREE. 22MB. Runs on CPU. 384-dim vectors.

Vector DB     ChromaDB (local persistent)
              FREE. No server required. Persists to disk.

Sparse index  rank_bm25 (pure Python)
              FREE. Exact keyword matching for section numbers.

Reranker      cross-encoder/ms-marco-MiniLM-L-6-v2
              FREE. Runs on CPU. ~6ms per chunk.

LLM           Claude API
              Haiku  — entity extraction, decomposition, context headers
              Sonnet — synthesis, reasoning agent

PDF parsing   pdfplumber + requests
              PDF acquisition: fully programmatic via fetcher.py
              Copilot handles ALL acquisition — no manual downloads.

Evaluation    ragas + custom regime consistency checker
Frontend      FastAPI + React (Phase 6)
```

Cost per query: ~$0.003. Index build cost: < $0.05 one-time.

---

## Repo structure

```
income_tax_rag/
│
├── config/
│   └── source_registry.py     DONE — URL registry for all corpus docs
│
├── corpus/
│   ├── __init__.py            DONE
│   ├── fetcher.py             DONE — downloads PDFs, validates, writes manifest
│   ├── ingestion.py           TODO — Step 1.2
│   ├── citation_extractor.py  TODO — Step 1.3
│   ├── embedder.py            TODO — Step 1.4
│   ├── index_store.py         TODO — Step 1.4
│   ├── manifest.json          AUTO — written by fetcher
│   ├── raw/                   PDFs land here — populated by fetcher.py
│   ├── processed/             chunks + citation graph land here
│   └── index/                 ChromaDB + BM25 index land here
│
├── conversation/
│   ├── dimensions.py          TODO — Step 2.1
│   ├── entity_extractor.py    TODO — Step 2.2
│   └── clarity_agent.py       TODO — Step 2.3
│
├── retrieval/
│   ├── decomposer.py          TODO — Step 3.1
│   ├── hybrid_search.py       TODO — Step 3.2
│   ├── graph_traverser.py     TODO — Step 3.3
│   └── reranker.py            TODO — Step 3.4
│
├── reasoning/
│   ├── tangible_synth.py      TODO — Step 3.5
│   ├── reasoning_agent.py     TODO — Step 3.6
│   └── citation_builder.py    TODO — Step 3.7
│
├── evaluation/
│   ├── golden_dataset.py      DONE — 10 verified situations FY 2025-26
│   ├── metrics.py             TODO — Step 4.1
│   ├── regime_checker.py      TODO — Step 4.1
│   └── ragas_runner.py        TODO — Step 4.2
│
├── tests/
│   ├── test_fetcher.py        TODO — Step 0.3
│   ├── test_ingestion.py      TODO — Steps 1.1, 1.2
│   ├── test_citation.py       TODO — Step 1.3
│   ├── test_retrieval.py      TODO — Steps 1.4, 3.2, 3.3, 3.4
│   ├── test_conversation.py   TODO — Steps 2.1, 2.2, 2.3
│   ├── test_reasoning.py      TODO — Steps 3.5, 3.6
│   └── test_pipeline.py       TODO — Step 5.1
│
├── experiments/               TODO — Phase 7
│   ├── exp1_embeddings.py
│   ├── exp2_chunking.py
│   ├── exp3_reranker.py
│   └── RESULTS.md
│
├── api/
│   └── main.py                TODO — Step 5.2
│
├── frontend/                  TODO — Phase 6
│
├── config.py                  DONE — all env-driven settings
├── main.py                    TODO — Step 5.1
├── requirements.txt           DONE
├── .env.template              DONE
└── COPILOT_SPEC.md            THIS FILE
```

---

## Files already built — understand before proceeding

### `evaluation/golden_dataset.py`
10 hand-verified income tax situations FY 2025-26. Ground truth for the
entire evaluation pipeline. Each entry has:
- `blocking_dimensions` — minimum known facts before retrieval can proceed
- `correct_sections` — every applicable section with reason
- `known_interactions` — cross-section constraints the answer must catch
- `regime_trap: True` — 2 situations where wrong regime = catastrophic failure
- `amendment_sensitive: True` — 7 situations requiring amended corpus

Never modify without re-verifying against the actual Income Tax Act.

### `config/source_registry.py`
Curated URL registry. Add one entry when a new Finance Act publishes.
Key helpers: `get_by_priority(n)`, `get_latest_act()`,
`get_by_golden_relevance(gd_id)`.

### `corpus/fetcher.py`
Programmatic PDF downloader. Validates PDF headers. Writes manifest.json.
Idempotent. This file already exists and works — do not regenerate it.
Copilot will extend the source registry and run the fetcher to acquire
all corpus documents.

### `config.py`
All configuration is env-driven. Import settings from here.
Never hardcode paths, model names, or thresholds in module code.

### `requirements.txt` and `.env.template`
Copy `.env.template` to `.env` and set `ANTHROPIC_API_KEY` before any
step that makes Claude API calls.

---

## Phase 0 — Environment and corpus acquisition

### Step 0.1 — Environment setup

IMPLEMENT:
```bash
cd income_tax_rag
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.template .env
# Open .env — set ANTHROPIC_API_KEY to your key
```

Create all required directories:
```bash
mkdir -p corpus/raw corpus/processed corpus/index/chroma
mkdir -p tests experiments api frontend
touch conversation/__init__.py retrieval/__init__.py
touch reasoning/__init__.py evaluation/__init__.py api/__init__.py
touch tests/__init__.py
```

VERIFY:
```bash
python -c "
import pdfplumber, chromadb, anthropic, ragas
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from langchain_text_splitters import SemanticChunker
print('All dependencies OK')
"
python -c "
import sys; sys.path.insert(0,'.')
from config import ANTHROPIC_API_KEY, SYNTHESIS_MODEL, FAST_MODEL
assert ANTHROPIC_API_KEY, 'ANTHROPIC_API_KEY not set in .env'
print(f'Config OK. Models: {FAST_MODEL} / {SYNTHESIS_MODEL}')
"
```

GATE: Both commands print OK with no errors.

---

### Step 0.2 — Extend source registry with full corpus

The existing `config/source_registry.py` has 3 Priority 1 sources.
Copilot must extend it to cover all documents needed for the 10 golden
dataset situations.

IMPLEMENT — open `config/source_registry.py` and add these entries to
SOURCE_REGISTRY:

```python
# Priority 2 — needed for GD_003, GD_005, GD_007
{
    "id": "IT_RULES_1962",
    "label": "Income Tax Rules 1962 — current",
    "url": "https://incometaxindia.gov.in/rules/income-tax-rules-1962.pdf",
    "priority": 2,
    "doc_type": "rules",
    "fy_applicable": "2025-26",
    "is_base_act": False,
    "supersedes": [],
    "golden_dataset_relevance": ["GD_005"],
},
{
    "id": "CBDT_CIRCULAR_01_2024",
    "label": "CBDT Circular 1/2024 — TDS salary FY 2023-24",
    "url": "https://incometaxindia.gov.in/communications/circular/circular-no-01-2024.pdf",
    "priority": 2,
    "doc_type": "circular",
    "fy_applicable": "2023-24",
    "is_base_act": False,
    "supersedes": [],
    "golden_dataset_relevance": ["GD_003"],
},
{
    "id": "CBDT_CIRCULAR_04_2024",
    "label": "CBDT Circular 4/2024 — Section 10 exemptions",
    "url": "https://incometaxindia.gov.in/communications/circular/circular-no-04-2024.pdf",
    "priority": 2,
    "doc_type": "circular",
    "fy_applicable": "2024-25",
    "is_base_act": False,
    "supersedes": [],
    "golden_dataset_relevance": [],
},
```

VERIFY:
```bash
python -c "
import sys; sys.path.insert(0,'.')
from config.source_registry import SOURCE_REGISTRY, get_by_priority, get_latest_act
p1 = get_by_priority(1)
p2 = get_by_priority(2)
act = get_latest_act()
assert len(p1) >= 3, f'Expected >= 3 P1 sources, got {len(p1)}'
assert len(p2) > len(p1), 'P2 should have more sources than P1'
assert act['fy_applicable'] == '2025-26', 'Latest act must be FY 2025-26'
print(f'Registry OK: {len(p1)} P1, {len(p2)} P2, latest={act[\"id\"]}')
"
```

GATE: Registry verify prints OK.

---

### Step 0.3 — Programmatic corpus acquisition

IMPLEMENT — create `tests/test_fetcher.py`:

```python
"""
Test suite for corpus/fetcher.py
Run: python -m pytest tests/test_fetcher.py -v
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from corpus.fetcher import _validate_pdf, _build_result, load_manifest

def test_validate_rejects_html():
    html = b"<html><body>Login required</body></html>" * 100
    r = _validate_pdf(html, "TEST")
    assert not r["valid"] and "HTML" in r["reason"]

def test_validate_rejects_tiny_file():
    r = _validate_pdf(b"%PDF tiny", "TEST")
    assert not r["valid"] and "small" in r["reason"].lower()

def test_validate_accepts_valid_pdf():
    valid = b"%PDF-1.4\n" + b"x" * 60000
    r = _validate_pdf(valid, "TEST")
    assert r["valid"]

def test_manifest_structure():
    m = load_manifest()
    assert "version" in m and "documents" in m

def test_build_result_structure():
    source = {"id": "T", "label": "T", "url": "http://x", "priority": 1, "doc_type": "act"}
    r = _build_result(source, "failed", None, error="test")
    assert r["status"] == "failed" and r["sha256"] is None
```

Run the fetcher:
```bash
python -m corpus.fetcher --priority 2
```

If any Priority 1 document fails (network error, URL changed), Copilot
must find the correct current URL from `incometaxindia.gov.in`, update
`config/source_registry.py`, and retry until all Priority 1 downloads
succeed. Priority 2 failures are acceptable for initial testing.

VERIFY:
```bash
python -m pytest tests/test_fetcher.py -v

python -c "
import json
from pathlib import Path
manifest = json.loads(Path('corpus/manifest.json').read_text())
docs = manifest['documents']
success = [d for d in docs.values() if d['status'] in ('success','skipped')]
p1_ids = ['IT_ACT_2025','IT_ACT_2024','IT_ACT_2024_NO2']
p1_ok = [d for d in success if d['id'] in p1_ids]
pdfs = list(Path('corpus/raw').glob('*.pdf'))
print(f'Downloaded: {len(success)}/{len(docs)} docs')
print(f'Priority 1: {len(p1_ok)}/{len(p1_ids)}')
print(f'PDFs on disk: {len(pdfs)}')
for d in success:
    print(f'  {d[\"id\"]}: {d[\"size_bytes\"]:,} bytes')
assert len(p1_ok) == len(p1_ids), 'All Priority 1 docs required'
assert len(pdfs) >= 3, 'At least 3 PDFs in corpus/raw required'
print('Corpus acquisition PASSED')
"
```

GATE: All 5 fetcher tests pass. At least 3 PDFs in corpus/raw.
All Priority 1 downloads succeed. Do not proceed until this gate passes.

---

## Phase 1 — Corpus pipeline

### Step 1.1 — PDF extraction smoke test

Before building the chunking pipeline, verify PDFs are readable and
section headers are detectable.

IMPLEMENT — create `tests/test_ingestion.py` with these two tests:

```python
"""
Test suite for corpus/ingestion.py
Run: python -m pytest tests/test_ingestion.py -v
"""
import re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pdfplumber

def test_pdfs_are_readable():
    pdfs = list(Path("corpus/raw").glob("*.pdf"))
    assert pdfs, "No PDFs in corpus/raw"
    for pdf_path in pdfs:
        with pdfplumber.open(pdf_path) as pdf:
            assert len(pdf.pages) > 10, f"{pdf_path.name} too few pages"
            text = pdf.pages[0].extract_text()
            assert text and len(text) > 100, f"{pdf_path.name} page 1 unreadable"
        print(f"  OK: {pdf_path.name} — {len(pdf.pages)} pages")

def test_section_headers_detectable():
    SECTION_HEADER = re.compile(
        r'^(CHAPTER\s+[IVXLC]+|Section\s+\d+[A-Z]{0,3}|\d+[A-Z]{0,3}\.\s)',
        re.MULTILINE
    )
    pdfs = list(Path("corpus/raw").glob("IT_ACT*.pdf"))
    assert pdfs, "No IT_ACT PDFs found"
    with pdfplumber.open(pdfs[0]) as pdf:
        sample = "\n".join(p.extract_text() or "" for p in pdf.pages[100:120])
    matches = SECTION_HEADER.findall(sample)
    assert len(matches) >= 5, f"Only {len(matches)} headers found in 20-page sample"
    print(f"  Found {len(matches)} section headers: {matches[:5]}")
```

VERIFY:
```bash
python -m pytest tests/test_ingestion.py::test_pdfs_are_readable \
                 tests/test_ingestion.py::test_section_headers_detectable -v
```

GATE: Both tests pass before building ingestion.py.

---

### Step 1.2 — `corpus/ingestion.py` — three-level chunking

IMPLEMENT three-level chunking pipeline. Use these exact regex patterns:

```python
SECTION_HEADER = re.compile(
    r'^(CHAPTER\s+[IVXLC]+|Section\s+\d+[A-Z]{0,3}|'
    r'\d+[A-Z]{0,3}\.\s+[A-Z]|\(\d+[a-z]?\)\s+[A-Z])',
    re.MULTILINE
)
CLAUSE_BOUNDARY = re.compile(
    r'\n\s*(?=Provided that|Explanation\s*[\d\-—]|'
    r'where\s+[a-z]+\s+means|\([ivxlc]+\)\s+[A-Z])'
)
```

Level 1 — split at SECTION_HEADER boundaries
Level 2 — split chunks > 300 tokens at CLAUSE_BOUNDARY
Level 3 — split chunks still > 600 tokens with LangChain SemanticChunker
          (breakpoint_threshold_type="percentile", amount=85)

Context headers — generate ONCE per document:
- Generate structural outline via Haiku (chapter names + section ranges, ~2000 tokens)
- Per chunk: call Haiku with outline + 2 neighbours before + target + 2 after
- Prompt: "Write exactly 2 sentences: (1) where this chunk sits by chapter/section,
  (2) what regulatory concept it covers. Include section numbers. No preamble."

Output per document: `corpus/processed/{doc_id}_chunks.jsonl`
Each line: chunk_id, doc_id, section_title, context_header, text,
           token_count, page_start, page_end, chunking_level

CLI: `python -m corpus.ingestion` (all docs) or `--doc IT_ACT_2025` (one doc)

IMPLEMENT — add to `tests/test_ingestion.py`:

```python
def test_no_chunk_exceeds_600_tokens():
    import json
    processed = list(Path("corpus/processed").glob("*_chunks.jsonl"))
    assert processed, "No chunks found — run corpus/ingestion.py first"
    for f in processed:
        chunks = [json.loads(l) for l in f.read_text().strip().split("\n") if l.strip()]
        violations = [c for c in chunks if c["token_count"] > 600]
        assert not violations, (
            f"{f.name}: {len(violations)} chunks > 600 tokens"
        )
        print(f"  {f.name}: {len(chunks)} chunks, max {max(c['token_count'] for c in chunks)} tokens")

def test_section_80c_not_split():
    import json
    processed = list(Path("corpus/processed").glob("IT_ACT*_chunks.jsonl"))
    assert processed, "No IT_ACT chunks"
    all_chunks = [json.loads(l) for f in processed
                  for l in f.read_text().strip().split("\n") if l.strip()]
    s80c = [c for c in all_chunks if "80C" in c.get("section_title","")]
    limit_found = any(
        "1,50,000" in c["text"] or "150000" in c["text"] or
        "one lakh fifty" in c["text"].lower()
        for c in s80c
    )
    assert limit_found, "80C deduction limit not found — clause likely split"
    print(f"  Section 80C: {len(s80c)} chunks, deduction limit found")

def test_all_chunks_have_context_headers():
    import json
    processed = list(Path("corpus/processed").glob("*_chunks.jsonl"))
    for f in processed:
        chunks = [json.loads(l) for l in f.read_text().strip().split("\n") if l.strip()]
        missing = [c["chunk_id"] for c in chunks if not c.get("context_header","").strip()]
        assert not missing, f"{len(missing)} chunks missing context_header: {missing[:3]}"
    print("  All chunks have context headers")

def test_chunk_count_sanity():
    import json
    processed = list(Path("corpus/processed").glob("*_chunks.jsonl"))
    total = sum(len(f.read_text().strip().split("\n")) for f in processed)
    assert 400 <= total <= 1500, f"Chunk count {total} outside range 400-1500"
    print(f"  Total chunks: {total}")
```

Run, then verify:
```bash
python -m corpus.ingestion
python -m pytest tests/test_ingestion.py -v
```

VERIFY — all 6 tests must pass:
```
test_pdfs_are_readable              PASSED
test_section_headers_detectable     PASSED
test_no_chunk_exceeds_600_tokens    PASSED
test_section_80c_not_split          PASSED
test_all_chunks_have_context_headers PASSED
test_chunk_count_sanity             PASSED
```

GATE: All 6 tests pass before Step 1.3.

---

### Step 1.3 — `corpus/citation_extractor.py`

IMPLEMENT regex citation extractor + graph builder. Use exactly these patterns:

```python
CITATION_PATTERNS = [
    (r'section\s+(\d+[A-Z]{0,3}(?:\(\d+[A-Z]?\)(?:\([a-z]+\))?)?)', 'section'),
    (r'sub-section\s+\((\d+[A-Z]?)\)', 'subsection'),
    (r'clause\s+\(([a-zA-Z]+)\)', 'clause'),
    (r'(first|second|third)\s+proviso(?:\s+to\s+section\s+\d+[A-Z]{0,3})?', 'proviso'),
    (r'Schedule\s+([IVX]+)', 'schedule'),
    (r'rule\s+(\d+[A-Z]{0,3}[A-Z]?)', 'rule'),
    (r'Finance\s+Act[,\s]+(\d{4})', 'finance_act'),
    (r'Circular\s+No\.\s*(\d+/\d{4})', 'circular'),
    (r'Notification\s+No\.\s*(\d+/\d{4})', 'notification'),
]
```

Resolution: BM25 lookup of citation text against all section_titles.
Accept if BM25 score > 0.5, else mark unresolved.

Output: `corpus/processed/citation_graph.json` and
        `corpus/processed/citation_stats.json`

IMPLEMENT — create `tests/test_citation.py`:

```python
"""
Test suite for corpus/citation_extractor.py
Run: python -m pytest tests/test_citation.py -v
"""
import json, re, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

GRAPH = Path("corpus/processed/citation_graph.json")
STATS = Path("corpus/processed/citation_stats.json")

def test_graph_exists_and_has_nodes():
    assert GRAPH.exists(), "citation_graph.json not found"
    g = json.loads(GRAPH.read_text())
    assert len(g) > 100, f"Only {len(g)} nodes"
    print(f"  Graph: {len(g)} nodes")

def test_80c_links_to_80cce():
    g = json.loads(GRAPH.read_text())
    s80c = {k:v for k,v in g.items()
            if "80C" in v.get("section_title","")
            and "80CCE" not in v.get("section_title","")
            and "80CCD" not in v.get("section_title","")}
    assert s80c, "No Section 80C nodes"
    found = any("80CCE" in c.get("citation_text","")
                for n in s80c.values() for c in n.get("outbound_citations",[]))
    assert found, "Section 80C does not link to 80CCE"
    print("  80C → 80CCE: FOUND")

def test_44ada_links_to_44ab():
    g = json.loads(GRAPH.read_text())
    s44ada = {k:v for k,v in g.items() if "44ADA" in v.get("section_title","")}
    if not s44ada:
        print("  SKIP: 44ADA not in corpus")
        return
    found = any("44AB" in c.get("citation_text","")
                for n in s44ada.values() for c in n.get("outbound_citations",[]))
    assert found, "44ADA does not link to 44AB"
    print("  44ADA → 44AB: FOUND")

def test_resolution_rate_above_60pct():
    assert STATS.exists(), "citation_stats.json not found"
    s = json.loads(STATS.read_text())
    assert s["resolution_rate"] >= 0.60, (
        f"Resolution rate {s['resolution_rate']:.1%} below 60%"
    )
    print(f"  Resolution rate: {s['resolution_rate']:.1%}")

def test_no_self_citations():
    g = json.loads(GRAPH.read_text())
    self_cites = [k for k,v in g.items()
                  if any(c.get("resolved_chunk_id")==k
                         for c in v.get("outbound_citations",[]))]
    assert not self_cites, f"{len(self_cites)} self-citations found"
    print("  No self-citations")

def test_regex_extracts_known_sections():
    from corpus.citation_extractor import CITATION_PATTERNS
    text = ("section 80CCE, sections 80C, 80CCC and 80CCD, "
            "sub-section (1B) of section 80CCD, rule 11UA, "
            "Finance Act, 2023, Circular No. 3/2025")
    extracted = []
    for pat, t in CITATION_PATTERNS:
        extracted.extend(re.findall(pat, text, re.IGNORECASE))
    assert any("80CCE" in str(m) for m in extracted), "80CCE not extracted"
    print(f"  Regex extracted: {extracted[:6]}")
```

Run, then verify:
```bash
python -m corpus.citation_extractor
python -m pytest tests/test_citation.py -v
```

VERIFY — all 6 tests pass.
GATE: All 6 citation tests pass before Step 1.4.

---

### Step 1.4 — `corpus/embedder.py` and `corpus/index_store.py`

IMPLEMENT `corpus/index_store.py`:
- `save_chunks(chunks)` / `load_chunks()` → `corpus/index/chunks_store.json`
- `save_bm25(index, chunk_ids)` / `load_bm25()` → pickle + JSON
- `get_chroma_collection()` → persistent ChromaDB collection

IMPLEMENT `corpus/embedder.py`:
- Embed: `context_header + "\n\n" + text` per chunk
- ChromaDB: collection `income_tax_chunks`, metadatas include section_title
- BM25: tokenise `text` only (lowercase split)
- Write `corpus/index/index_meta.json` after indexing

CLI: `python -m corpus.embedder`

IMPLEMENT — create `tests/test_retrieval.py` with these 6 tests:

```python
"""
Retrieval pipeline test suite
Run: python -m pytest tests/test_retrieval.py -v
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_index_meta_exists():
    meta = json.loads(Path("corpus/index/index_meta.json").read_text())
    assert meta["total_chunks"] >= 400
    print(f"  Index: {meta['total_chunks']} chunks")

def test_dense_finds_80c():
    from corpus.index_store import get_chroma_collection
    r = get_chroma_collection().query(
        query_texts=["80C investment deduction PPF ELSS limit"], n_results=5)
    titles = [m["section_title"] for m in r["metadatas"][0]]
    assert any("80C" in t for t in titles), f"80C not in dense top-5: {titles}"
    print(f"  Dense top-5 for 80C query: {titles}")

def test_bm25_exact_section_match():
    from corpus.index_store import load_bm25, load_chunks
    bm25, ids = load_bm25()
    chunks = load_chunks()
    scores = bm25.get_scores("section 44ada presumptive".split())
    top = [ids[i] for i,_ in sorted(enumerate(scores),key=lambda x:x[1],reverse=True)[:5]]
    titles = [chunks[c]["section_title"] for c in top if c in chunks]
    assert any("44ADA" in t for t in titles), f"44ADA not in BM25 top-5: {titles}"
    print(f"  BM25 top-5 for 44ADA: {titles}")

def test_dense_finds_penalty_section():
    from corpus.index_store import get_chroma_collection
    r = get_chroma_collection().query(
        query_texts=["penalty late filing income tax return"], n_results=5)
    titles = [m["section_title"] for m in r["metadatas"][0]]
    penalty_sections = {"234F","271","139","234A","234B"}
    assert any(any(ps in t for ps in penalty_sections) for t in titles), (
        f"No penalty section in top-5: {titles}"
    )
    print(f"  Dense top-5 for penalty query: {titles}")

def test_chroma_count_matches_meta():
    from corpus.index_store import get_chroma_collection
    meta = json.loads(Path("corpus/index/index_meta.json").read_text())
    count = get_chroma_collection().count()
    assert count == meta["total_chunks"], f"ChromaDB {count} != meta {meta['total_chunks']}"
    print(f"  ChromaDB count matches meta: {count}")

def test_bm25_dense_partial_overlap():
    from corpus.index_store import get_chroma_collection, load_bm25, load_chunks
    coll = get_chroma_collection()
    bm25, ids = load_bm25()
    q = "home loan interest deduction self occupied"
    dense_ids = set(coll.query(query_texts=[q], n_results=10)["ids"][0])
    scores = bm25.get_scores(q.lower().split())
    bm25_ids = {ids[i] for i,_ in sorted(enumerate(scores),key=lambda x:x[1],reverse=True)[:10]}
    overlap = dense_ids & bm25_ids
    assert 1 <= len(overlap) < 10, f"Overlap {len(overlap)}: should be partial"
    print(f"  Dense ∩ BM25 overlap: {len(overlap)}/10 (partial = both adding signal)")
```

Run, then verify:
```bash
python -m corpus.embedder
python -m pytest tests/test_retrieval.py -v
```

VERIFY — all 6 index tests pass.
GATE: All 6 pass. Phase 1 complete — corpus is chunked, graphed, indexed.

---

## Phase 2 — Conversation pipeline

### Step 2.1 — `conversation/dimensions.py`

IMPLEMENT DIMENSIONS dict with these exact fields per entry:
`blocking`, `question`, `valid_values`, `extraction_hint` (blocking dims),
`trigger_keywords` (non-blocking dims), `why_blocking` (blocking only).

Blocking dimensions: `tax_regime`, `income_type`, `residential_status`
Important dimensions: `property_owned`, `employer_type`, `age_bracket`,
                      `business_turnover`
Contextual dimensions: `nps_contribution`, `let_out_property`,
                        `foreign_income`, `has_hra`

Also define: `BLOCKING_PRIORITY = ["tax_regime", "income_type", "residential_status"]`

IMPLEMENT — create `tests/test_conversation.py`:

```python
"""
Conversation pipeline test suite
Run: python -m pytest tests/test_conversation.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def test_dimensions_structure():
    from conversation.dimensions import DIMENSIONS, BLOCKING_PRIORITY
    blocking = [k for k,v in DIMENSIONS.items() if v["blocking"]]
    assert set(BLOCKING_PRIORITY) == set(blocking)
    for k,v in DIMENSIONS.items():
        assert "blocking" in v and "question" in v
        assert len(v["question"]) > 20, f"{k} question too short"
    print(f"  {len(blocking)} blocking, {len(DIMENSIONS)-len(blocking)} non-blocking")

def test_golden_situations_use_defined_dimensions():
    from conversation.dimensions import DIMENSIONS
    from evaluation.golden_dataset import GOLDEN_DATASET
    dim_keys = set(DIMENSIONS.keys())
    for s in GOLDEN_DATASET:
        for k in s["blocking_dimensions"]:
            assert k in dim_keys, f"{s['id']} uses undefined dimension '{k}'"
    print(f"  All {len(GOLDEN_DATASET)} golden situations use defined dimensions")
```

VERIFY:
```bash
python -m pytest tests/test_conversation.py::test_dimensions_structure \
                 tests/test_conversation.py::test_golden_situations_use_defined_dimensions -v
```

GATE: Both tests pass.

---

### Step 2.2 — `conversation/entity_extractor.py`

IMPLEMENT Haiku-powered entity extractor. System prompt uses DIMENSIONS
to tell the model what to extract. Returns dict with all DIMENSIONS keys.
Values from valid_values or null. Never infers — if not stated, null.

IMPLEMENT — add to `tests/test_conversation.py`:

```python
def test_extract_gd001_old_regime():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("I am salaried at 12 lakhs, PPF 1.5L, NPS 50K, old regime.")
    assert r["tax_regime"] == "old", f"Expected old, got {r['tax_regime']}"
    assert r["income_type"] == "salaried"
    print(f"  GD_001: {r}")

def test_extract_gd003_new_regime():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Salaried 15L, considering new tax regime FY 2025-26.")
    assert r["tax_regime"] == "new", f"Expected new, got {r['tax_regime']}"
    print(f"  GD_003: {r}")

def test_extract_gd010_nri():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Indian citizen in Dubai, 130 days in India, Indian income 20L.")
    assert r.get("residential_status") in ("nri","nri_test","rnor")
    print(f"  GD_010: {r}")

def test_extract_ambiguous_regime_is_null():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("Freelance consultant, 40L digital receipts, no investments.")
    assert r.get("tax_regime") is None, f"Regime should be null: {r['tax_regime']}"
    print(f"  GD_002 ambiguous: regime=null (correct)")

def test_no_hallucination_on_vague_input():
    from conversation.entity_extractor import extract_entities
    r = extract_entities("I earn money and pay taxes.")
    nulls = sum(1 for v in r.values() if v is None)
    assert nulls >= len(r) * 0.7, f"Too few nulls on vague input: {r}"
    print(f"  Vague input: {nulls}/{len(r)} null (no hallucination)")
```

VERIFY:
```bash
python -m pytest tests/test_conversation.py -v
# 7 total tests must pass
```

GATE: All 7 tests pass.

---

### Step 2.3 — `conversation/clarity_agent.py`

IMPLEMENT with:
- Blocking check in BLOCKING_PRIORITY order
- HyDE gap detection for non-blocking dims (Haiku generates hypothetical
  answer sketch, lists assumed dimensions)
- Max 3 turns hard cap
- Single question per turn, never repeats dimension

IMPLEMENT — add to `tests/test_conversation.py`:

```python
def test_asks_regime_first():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":None,"income_type":"salaried",
                         "residential_status":"resident"}, "I am salaried.", 0)
    assert r["action"] == "clarify" and r["dimension"] == "tax_regime"
    print(f"  Asks regime first: {r['question'][:60]}...")

def test_proceeds_when_clear():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":"old","income_type":"salaried",
                         "residential_status":"resident"}, "Old regime salaried.", 0)
    assert r["action"] == "proceed"
    print("  Clear situation → proceed")

def test_hard_cap_at_3_turns():
    from conversation.clarity_agent import get_next_action
    r = get_next_action({"tax_regime":None,"income_type":None,
                         "residential_status":None}, "I pay taxes.", 3)
    assert r["action"] == "proceed", f"Should force proceed at turn 3, got {r}"
    print("  Turn 3 → forced proceed")
```

VERIFY:
```bash
python -m pytest tests/test_conversation.py -v
# All 10 tests must pass
```

GATE: All 10 conversation tests pass. Phase 2 complete.

---

## Phase 3 — Retrieval and reasoning pipeline

### Step 3.1 — `retrieval/decomposer.py`

IMPLEMENT Haiku-powered query decomposer. Input: situation + entity map.
Output: 3-5 sub-queries with `query`, `type` (tangible/intangible),
`section_hint`. Also generate one step-back abstract version per tangible
query to widen retrieval surface.

IMPLEMENT — add to `tests/test_retrieval.py`:

```python
def test_decomposer_gd001():
    from retrieval.decomposer import decompose
    from evaluation.golden_dataset import GOLDEN_DATASET
    gd1 = next(s for s in GOLDEN_DATASET if s["id"]=="GD_001")
    qs = decompose(gd1["situation"], gd1["blocking_dimensions"])
    text = " ".join(q["query"] for q in qs)
    assert "80C" in text or "deduction" in text.lower()
    assert "NPS" in text or "80CCD" in text
    assert any(q["type"]=="tangible" for q in qs)
    print(f"  GD_001: {len(qs)} sub-queries: {[q['type'] for q in qs]}")

def test_decomposer_generates_intangible():
    from retrieval.decomposer import decompose
    qs = decompose("15L salaried, PPF 1.5L. Old or new regime?",
                   {"tax_regime":"ambiguous","income_type":"salaried","residential_status":"resident"})
    assert any(q["type"]=="intangible" for q in qs), "Regime comparison needs intangible"
    print(f"  Regime comparison: {sum(1 for q in qs if q['type']=='intangible')} intangible queries")
```

VERIFY:
```bash
python -m pytest tests/test_retrieval.py -v
# All previous + 2 new decomposer tests
```

GATE: All retrieval tests pass.

---

### Step 3.2 — `retrieval/hybrid_search.py`

IMPLEMENT dense + BM25 + RRF merge.
RRF formula: score(d) += 1/(k + rank), k=60, for each ranked list.
`multi_query_search(sub_queries)`: union results, deduplicate keeping
highest RRF score, cap at MAX_RERANK_CANDIDATES (40).

IMPLEMENT — add to `tests/test_retrieval.py`:

```python
def test_hybrid_search_returns_results():
    from retrieval.hybrid_search import hybrid_search
    r = hybrid_search("Section 80C deduction limit", top_k=10)
    assert len(r) >= 5
    assert all("chunk_id" in x and "rrf_score" in x for x in r)
    print(f"  Hybrid: {len(r)} results")

def test_multi_query_deduplicates():
    from retrieval.hybrid_search import multi_query_search
    from config import MAX_RERANK_CANDIDATES
    qs = [{"query":"80C limit","type":"tangible"},
          {"query":"PPF ELSS deduction","type":"tangible"},
          {"query":"Chapter VIA overview","type":"tangible"}]
    r = multi_query_search(qs)
    ids = [x["chunk_id"] for x in r]
    assert len(ids) == len(set(ids)), "Duplicates in multi-query"
    assert len(r) <= MAX_RERANK_CANDIDATES
    print(f"  Multi-query: {len(r)} unique (cap={MAX_RERANK_CANDIDATES})")
```

VERIFY:
```bash
python -m pytest tests/test_retrieval.py -v
```

GATE: All tests pass.

---

### Step 3.3 — `retrieval/graph_traverser.py`

IMPLEMENT citation traversal. Track visited set. Never add same chunk twice.

```python
def traverse_citations(retrieved_chunk_ids, citation_graph,
                       max_depth=2, max_additional_chunks=10) -> list:
```

IMPLEMENT — add to `tests/test_retrieval.py`:

```python
def test_traversal_no_infinite_loop():
    from retrieval.graph_traverser import traverse_citations
    cyclic = {
        "A": {"outbound_citations": [{"resolved_chunk_id":"B","citation_text":"sec B"}]},
        "B": {"outbound_citations": [{"resolved_chunk_id":"A","citation_text":"sec A"}]},
    }
    r = traverse_citations(["A"], cyclic, max_depth=5)
    assert len(r) == 2, f"Expected 2, got {len(r)}"
    print("  Cycle handled correctly")

def test_traversal_respects_cap():
    from retrieval.graph_traverser import traverse_citations
    import json
    from pathlib import Path
    from corpus.index_store import load_chunks
    graph = json.loads(Path("corpus/processed/citation_graph.json").read_text())
    chunks = load_chunks()
    seeds = list(chunks.keys())[:3]
    r = traverse_citations(seeds, graph, max_depth=2, max_additional_chunks=5)
    assert len(r) - len(seeds) <= 5
    print(f"  Traversal added {len(r)-len(seeds)} chunks (cap=5)")
```

VERIFY:
```bash
python -m pytest tests/test_retrieval.py -v
```

GATE: All tests pass.

---

### Step 3.4 — `retrieval/reranker.py`

IMPLEMENT cross-encoder reranker using
`cross-encoder/ms-marco-MiniLM-L-6-v2`.
Input to model: (situation_text, context_header + "\n" + chunk_text).
CRITICAL: always rerank against the ORIGINAL situation, not sub-queries.

IMPLEMENT — add to `tests/test_retrieval.py`:

```python
def test_reranker_new_regime_boundary():
    from retrieval.reranker import rerank
    from corpus.index_store import load_chunks
    chunks = load_chunks()
    s115bac = [k for k,v in chunks.items() if "115BAC" in v.get("section_title","")]
    s80c = [k for k,v in chunks.items()
            if "80C" in v.get("section_title","")
            and "80CCE" not in v.get("section_title","")
            and "80CCD" not in v.get("section_title","")]
    if not s115bac or not s80c:
        print("  SKIP: 115BAC or 80C not indexed")
        return
    situation = "I am salaried at 15L filing under the new tax regime."
    ranked = rerank(situation, s115bac[:1]+s80c[:1], chunks, top_n=2)
    assert ranked[0]["chunk_id"] in s115bac, "115BAC must rank above 80C for new regime"
    print("  New regime: 115BAC > 80C — regime boundary PASSED")

def test_reranker_returns_sorted_top_n():
    from retrieval.reranker import rerank
    from corpus.index_store import load_chunks
    chunks = load_chunks()
    candidates = list(chunks.keys())[:15]
    ranked = rerank("Salaried, home loan, NPS.", candidates, chunks, top_n=6)
    assert len(ranked) == 6
    scores = [r["score"] for r in ranked]
    assert scores == sorted(scores, reverse=True)
    print(f"  Reranker: 6 results, score range {scores[-1]:.3f}–{scores[0]:.3f}")
```

VERIFY:
```bash
python -m pytest tests/test_retrieval.py -v
# All 14 retrieval tests must pass
```

GATE: All 14 tests pass. Phase 3 retrieval complete.

---

### Step 3.5 — `reasoning/tangible_synth.py`

IMPLEMENT Sonnet synthesis. Every claim must cite a section number.
Explicitly exclude inapplicable regime sections. Surface cross-section
interactions (80CCE cap, 44AD depreciation trap, etc.).

IMPLEMENT — create `tests/test_reasoning.py`:

```python
"""
Reasoning pipeline test suite
Run: python -m pytest tests/test_reasoning.py -v
"""
import sys, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def _full_retrieval(gd_id):
    import json
    from retrieval.decomposer import decompose
    from retrieval.hybrid_search import multi_query_search
    from retrieval.graph_traverser import traverse_citations
    from retrieval.reranker import rerank
    from corpus.index_store import load_chunks
    from evaluation.golden_dataset import GOLDEN_DATASET
    gd = next(s for s in GOLDEN_DATASET if s["id"]==gd_id)
    chunks = load_chunks()
    graph = json.loads(Path("corpus/processed/citation_graph.json").read_text())
    qs = decompose(gd["situation"], gd["blocking_dimensions"])
    cands = multi_query_search(qs)
    traversed = traverse_citations([c["chunk_id"] for c in cands], graph)
    ranked = rerank(gd["situation"], traversed, chunks, top_n=6)
    return gd, ranked, chunks

def test_synth_gd001_cites_80c():
    from reasoning.tangible_synth import synthesise
    gd, ranked, chunks = _full_retrieval("GD_001")
    r = synthesise(gd["situation"], gd["blocking_dimensions"], ranked, chunks,
                   [{"query":"applicable deductions","type":"tangible"}])
    assert "80C" in r["answer"]
    assert "80CCD" in r["answer"] or "NPS" in r["answer"]
    assert "1,50,000" in r["answer"] or "1.5" in r["answer"]
    print(f"  GD_001 synthesis cites required sections")

def test_synth_gd003_excludes_80c():
    from reasoning.tangible_synth import synthesise
    gd, ranked, chunks = _full_retrieval("GD_003")
    entity_map = {**gd["blocking_dimensions"], "tax_regime": "new"}
    r = synthesise(gd["situation"], entity_map, ranked, chunks,
                   [{"query":"new regime sections","type":"tangible"}])
    text = r["answer"]
    if "80C" in text:
        assert any(p in text.lower() for p in
                   ["not applicable","cannot claim","not available"]), (
            "80C mentioned for new regime without explicit exclusion"
        )
    print("  GD_003: 80C correctly excluded or marked N/A")

def test_answer_contains_section_references():
    from reasoning.tangible_synth import synthesise
    gd, ranked, chunks = _full_retrieval("GD_001")
    r = synthesise(gd["situation"], gd["blocking_dimensions"], ranked, chunks,
                   [{"query":"deductions","type":"tangible"}])
    refs = re.findall(r'[Ss]ection\s+\d+[A-Z]{0,3}', r["answer"])
    assert len(refs) >= 2, f"Expected >= 2 section refs, found {len(refs)}"
    print(f"  Found {len(refs)} section references in synthesis")
```

VERIFY:
```bash
python -m pytest tests/test_reasoning.py -v
```

GATE: All 3 synthesis tests pass.

---

### Step 3.6 — `reasoning/reasoning_agent.py`

IMPLEMENT Sonnet chain-of-thought agent for intangible questions.
Show numerical working. State law outcome, not financial advice.
Flag explicitly when retrieved context is insufficient.

IMPLEMENT — add to `tests/test_reasoning.py`:

```python
def test_agent_shows_numerical_working():
    from reasoning.reasoning_agent import reason
    gd, ranked, chunks = _full_retrieval("GD_003")
    r = reason(gd["situation"], gd["blocking_dimensions"], ranked, chunks,
               [{"query":"which regime gives lower tax","type":"intangible"}])
    assert any(c.isdigit() for c in r["reasoning"]), "Must show numerical working"
    advice = ["you should choose","i recommend","you must go with"]
    assert not any(p in r["reasoning"].lower() for p in advice), "Must not give advice"
    print(f"  Agent shows working: {r['reasoning'][:150]}...")

def test_agent_flags_empty_context():
    from reasoning.reasoning_agent import reason
    from corpus.index_store import load_chunks
    chunks = load_chunks()
    r = reason("Section 10 exemptions query", {"tax_regime":"old"}, [], chunks,
               [{"query":"section 10","type":"intangible"}])
    insufficient = ["insufficient","not enough","cannot determine","unable to","not found"]
    assert any(p in r["reasoning"].lower() for p in insufficient), (
        f"Agent must flag empty context. Got: {r['reasoning'][:200]}"
    )
    print("  Agent flags empty context correctly")
```

VERIFY:
```bash
python -m pytest tests/test_reasoning.py -v
# All 5 tests must pass
```

GATE: All 5 reasoning tests pass. Phase 3 complete.

---

## Phase 4 — Evaluation harness

### Step 4.1 — `evaluation/metrics.py` and `evaluation/regime_checker.py`

IMPLEMENT four metrics (all return 0.0–1.0):

**context_precision(retrieved_chunks, correct_sections)** — fraction of
retrieved chunks matching correct_sections

**context_recall(retrieved_chunks, correct_sections)** — fraction of
correct_sections found in retrieved chunks

**faithfulness_score(answer_text, context_chunks, situation)** — Haiku
as judge: fraction of answer claims grounded in context (not model memory)

**regime_consistency(entity_map, answer_text, retrieved_titles)** in
`evaluation/regime_checker.py`:
```python
OLD_REGIME_ONLY = {"80C","80D","24b","80TTA","80G","80E","80GG",
                   "80TTB","80CCC","80CCD1","80GGB","80GGC"}
NEW_REGIME_ONLY = {"115BAC"}
# Returns 1.0 if consistent, 0.0 if violation detected
```

VERIFY:
```bash
python -c "
import sys; sys.path.insert(0,'.')
from evaluation.metrics import context_precision, context_recall
from evaluation.regime_checker import check_regime_consistency

correct = [{'section':'80C'},{'section':'80CCD1B'}]
retrieved = [{'section_title':'Section 80C'},{'section_title':'Section 115BAC'}]
p = context_precision(retrieved, correct)
r = context_recall(retrieved, correct)
assert 0.4 <= p <= 0.6, f'Precision: {p}'
assert 0.4 <= r <= 0.6, f'Recall: {r}'

v = check_regime_consistency({'tax_regime':'new'}, '80C applies', ['80C'])
assert v == 0.0, 'Should detect violation'
ok = check_regime_consistency({'tax_regime':'new'}, '115BAC applies', ['115BAC'])
assert ok == 1.0

print('Metric smoke tests PASSED')
"
```

GATE: Smoke tests pass.

---

### Step 4.2 — `evaluation/ragas_runner.py`

IMPLEMENT full pipeline evaluation over all 10 golden dataset situations.

Output this exact table format plus failure analysis with root cause
and suggested fix per failing situation:

```
┌──────────┬──────────────────────────────────────┬──────────┬─────────┬─────────────┬────────────────┐
│ ID       │ Label                                │ Prec.    │ Recall  │ Faithful.   │ Regime Consist.│
├──────────┼──────────────────────────────────────┼──────────┼─────────┼─────────────┼────────────────┤
│ GD_001   │ Salaried, old regime, NPS carve-out  │ x.xx     │ x.xx    │ x.xx        │ x.xx           │
...
│ AVERAGE  │                                      │ x.xx     │ x.xx    │ x.xx        │ x.xx           │
└──────────┴──────────────────────────────────────┴──────────┴─────────┴─────────────┴────────────────┘
```

Minimum passing thresholds:
- Context precision  >= 0.75
- Context recall     >= 0.80
- Faithfulness       >= 0.85
- Regime consistency == 1.00  ← hard stop if violated on any situation

VERIFY:
```bash
python -m evaluation.ragas_runner
```

GATE: All thresholds met. Regime consistency must be 1.00 across all 10
situations. If any situation shows 0.00 regime consistency, stop and fix
the clarity agent or reranker before proceeding. This is not a score to
improve — it is a system-level correctness bug.

---

## Phase 5 — Orchestrator and API

### Step 5.1 — `main.py` — pipeline orchestrator

IMPLEMENT `run_pipeline(situation_text, session)` wiring all four layers.

Session dict:
```python
session = {"entity_map": {}, "turn_count": 0,
           "clarification_history": [], "situation_text": ""}
```

Returns `{"type":"clarification","question":"..."}` or
         `{"type":"answer","applicable_sections":[...],"reasoning":"...",
           "citations":[...],"regime":"old/new","confidence":"high/partial"}`

IMPLEMENT — create `tests/test_pipeline.py`:

```python
"""
End-to-end pipeline tests
Run: python -m pytest tests/test_pipeline.py -v
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

def _fresh_session():
    return {"entity_map":{},"turn_count":0,"clarification_history":[],"situation_text":""}

def test_gd001_returns_answer():
    from main import run_pipeline
    from evaluation.golden_dataset import GOLDEN_DATASET
    gd1 = next(s for s in GOLDEN_DATASET if s["id"]=="GD_001")
    r = run_pipeline(gd1["situation"], _fresh_session())
    assert r["type"] == "answer", f"Expected answer, got clarification: {r.get('question')}"
    sections = [s.get("section","") for s in r.get("applicable_sections",[])]
    assert any("80C" in s for s in sections), f"80C missing: {sections}"
    print(f"  GD_001: answer with {len(sections)} sections")

def test_ambiguous_triggers_clarification():
    from main import run_pipeline
    r = run_pipeline("I earn 12 lakhs. What deductions can I claim?", _fresh_session())
    assert r["type"] == "clarification"
    assert "regime" in r["question"].lower()
    print(f"  Ambiguous → clarification: {r['question'][:60]}...")

def test_gd003_no_regime_mixing():
    from main import run_pipeline
    from evaluation.golden_dataset import GOLDEN_DATASET
    from evaluation.regime_checker import check_regime_consistency, OLD_REGIME_ONLY
    gd3 = next(s for s in GOLDEN_DATASET if s["id"]=="GD_003")
    session = _fresh_session()
    r = run_pipeline(gd3["situation"], session)
    if r["type"] == "clarification":
        session["entity_map"]["tax_regime"] = "new"
        session["turn_count"] = 1
        r = run_pipeline(gd3["situation"], session)
    if r["type"] == "answer":
        answer_text = r.get("reasoning","") + str(r.get("applicable_sections",""))
        titles = [s.get("section","") for s in r.get("applicable_sections",[])]
        score = check_regime_consistency({"tax_regime":"new"}, answer_text, titles)
        assert score == 1.00, f"REGIME VIOLATION in GD_003: {titles}"
        print("  GD_003 regime boundary: PASSED")

def test_session_persists_across_turns():
    from main import run_pipeline
    session = _fresh_session()
    run_pipeline("I earn 12 lakhs. What deductions?", session)
    t1 = session["turn_count"]
    run_pipeline("I use the old regime.", session)
    assert session["turn_count"] > t1
    assert session["entity_map"].get("tax_regime") is not None
    print(f"  Session: turn_count={session['turn_count']}, map={session['entity_map']}")
```

VERIFY:
```bash
python -m pytest tests/test_pipeline.py -v
# All 4 tests must pass
```

GATE: All 4 pipeline tests pass. GD_003 regime boundary is a hard gate.

---

### Step 5.2 — `api/main.py` — FastAPI

IMPLEMENT three endpoints:
- `POST /session` → `{"session_id": "uuid"}`
- `POST /session/{id}/message` body `{"text":"..."}` → answer or clarification
- `GET /session/{id}/history` → list of turns

Sessions: in-memory dict keyed by session_id.

VERIFY:
```bash
uvicorn api.main:app --reload --port 8000 &
sleep 2

python -c "
import requests
r = requests.post('http://localhost:8000/session')
assert r.status_code == 200
sid = r.json()['session_id']
r = requests.post(f'http://localhost:8000/session/{sid}/message',
                  json={'text':'I earn 12L salaried. Deductions?'})
assert r.status_code == 200 and r.json()['type'] in ('clarification','answer')
r = requests.get(f'http://localhost:8000/session/{sid}/history')
assert r.status_code == 200 and len(r.json()) >= 1
print('API PASSED')
"
```

GATE: API tests pass.

---

## Phase 6 — Frontend (React)

IMPLEMENT React chat interface in `frontend/`:

```bash
cd frontend
npx create-react-app . --template typescript
npm install axios
```

Components:
- `ChatWindow` — scrollable thread
- `MessageBubble` — user (right) / assistant (left)
- `ClarificationPrompt` — distinct styling from answer messages
- `CitationPanel` — expandable, shows section number + excerpt + source doc
- `RegimeIndicator` — OLD REGIME / NEW REGIME badge on every answer
- `SectionCard` — one card per applicable section

Design rule: citations are first-class. Every claim is traceable to a
section without extra clicks.

VERIFY — manual test with GD_001 and GD_003:
```bash
cd frontend && npm start
# GD_001: confirm OLD REGIME badge, Section 80C card, Section 80CCD(1B) card
# GD_003: confirm NEW REGIME badge, NO 80C card visible
```

GATE: Both manual scenarios pass visual inspection.

---

## Phase 7 — Experiments

Run after Phase 4 evaluation is complete. Document in `experiments/RESULTS.md`.

### Experiment 1 — Embedding model comparison
`experiments/exp1_embeddings.py`
Compare context recall on all 10 golden situations:
1. `all-MiniLM-L6-v2` — 22MB (current)
2. `all-mpnet-base-v2` — 420MB
3. OpenAI `text-embedding-3-small` — API

Expected: MiniLM within 5-10% of mpnet. Gap does not justify 20x size.

### Experiment 2 — Chunking ablation
`experiments/exp2_chunking.py`
Compare context recall for GD_001, GD_004, GD_008:
1. Fixed 512-token naive (baseline)
2. Structure-aware only
3. Full three-level (current)

Expected: naive loses 15-25% recall on long sections.

### Experiment 3 — Reranker impact
`experiments/exp3_reranker.py`
Run GD_003 with and without cross-encoder.
Measure regime consistency in both cases.

Expected: without reranker, ~30% regime mixing. With: 0%.

---

## Full test inventory

```
tests/test_fetcher.py         5 tests  — PDF validation, manifest
tests/test_ingestion.py       6 tests  — chunk quality, section integrity
tests/test_citation.py        6 tests  — graph structure, resolution rate
tests/test_retrieval.py      14 tests  — index, dense, BM25, hybrid, graph, reranker
tests/test_conversation.py   10 tests  — dimensions, extraction, clarity
tests/test_reasoning.py       5 tests  — synthesis quality, regime exclusion
tests/test_pipeline.py        4 tests  — end-to-end, session, regime boundary

Total: 50 tests
```

Run full suite before any commit:
```bash
python -m pytest tests/ -v --tb=short
```

Target before Phase 5: 50/50 passing.

---

## Running order — complete sequence

```bash
# Phase 0 — environment + acquisition
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.template .env          # set ANTHROPIC_API_KEY
python -m pytest tests/test_fetcher.py -v   # must pass first
python -m corpus.fetcher --priority 2        # fetch all corpus PDFs

# Phase 1 — corpus pipeline (implement, then verify each step)
python -m corpus.ingestion
python -m pytest tests/test_ingestion.py -v
python -m corpus.citation_extractor
python -m pytest tests/test_citation.py -v
python -m corpus.embedder
python -m pytest tests/test_retrieval.py -v

# Phase 2 — conversation (implement, then verify)
python -m pytest tests/test_conversation.py -v

# Phase 3 — retrieval + reasoning (implement, then verify)
python -m pytest tests/test_retrieval.py -v     # after hybrid + graph + reranker
python -m pytest tests/test_reasoning.py -v

# Phase 4 — evaluation
python -m evaluation.ragas_runner               # must hit all thresholds

# Phase 5 — orchestrator + API
python -m pytest tests/test_pipeline.py -v
uvicorn api.main:app --reload --port 8000

# Phase 6 — frontend
cd frontend && npm install && npm start

# Full suite at any time
python -m pytest tests/ -v --tb=short
```

---

## What this demonstrates to an interviewer

| Decision | Failure it prevents |
|---|---|
| Three-level chunking | Clause fragmentation in regulatory text |
| Context headers via sliding window | Lost document position in embeddings |
| Regex citation graph (zero token cost) | Dangling references in cross-section answers |
| Hybrid retrieval BM25 + dense | Vocabulary mismatch on exact section numbers |
| HyDE gap detection in clarity agent | Ambiguous situation → wrong regime retrieval |
| Multi-query decomposition | Single vector search missing multi-topic situations |
| Rerank against original query | Sub-query optimisation masking actual answer need |
| Regime consistency evaluator | Catastrophic old/new regime mixing |
| 50-test suite with phase gates | No phase proceeds on broken foundations |
| Golden dataset before any code | Evaluation-first development, not demo-first |
| Cheap stack MiniLM + ChromaDB | Cost-quality tradeoff demonstrated, not assumed |
| Experiment suite | Numbers to back up every design choice |

Resume language (fill in actual numbers after evaluation):
"Production RAG for Indian income tax compliance — hybrid retrieval,
citation graph traversal, agentic clarification. Evaluated on 10-situation
golden dataset: context recall X.XX, faithfulness X.XX, regime consistency
1.00 on FY 2025-26 rules. Stack: ChromaDB + BM25 + cross-encoder,
< $0.004 per query."
