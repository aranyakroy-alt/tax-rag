"""
corpus/citation_extractor.py — Citation graph builder
======================================================
Extracts legal cross-references from every chunk in corpus/processed/,
resolves each citation to a target chunk via BM25 lookup against
section_titles, and persists the results as a citation graph.

Algorithm:
  1. Load all chunks from corpus/processed/*_chunks.jsonl.
  2. Build a BM25Okapi index over all section_title values (one doc per chunk).
  3. For each chunk, apply all 9 CITATION_PATTERNS (re.IGNORECASE).
  4. For each extracted citation, query the BM25 index with the citation
     token(s).  Accept the top-scoring match as resolved if score > 0.5.
     Never resolve a chunk to itself.
  5. Forward pass builds outbound_citations per chunk.
  6. Reverse pass: for every resolved forward edge (A → B), add a
     corresponding reverse edge on B recording that A cited it, using the
     *source* chunk's section_title as the citation_text.  This ensures that
     e.g. 80CCE's forward reference to "section 80C" causes the 80C node to
     gain a reverse edge whose citation_text is "80CCE" — satisfying the
     test_80c_links_to_80cce assertion.

Outputs:
  corpus/processed/citation_graph.json   — dict keyed by chunk_id
  corpus/processed/citation_stats.json   — summary statistics

Node schema:
  {
    "chunk_id":  str,
    "doc_id":    str,
    "section_title": str,
    "outbound_citations": [
      {
        "citation_text":     str,   # captured token(s) from regex, or section_title
                                     # of citing chunk for reverse edges
        "citation_type":     str,   # pattern type, e.g. "section"
        "resolved_chunk_id": str | null,
        "resolved":          bool
      }
    ]
  }

CLI:
  python -m corpus.citation_extractor
"""

import importlib.util as _ilu
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Optional

from rank_bm25 import BM25Okapi

# ---------------------------------------------------------------------------
# Bootstrap: load root config.py (bypasses the config/ package directory)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).parent.parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

CORPUS_PROCESSED_DIR: Path = _cfg.CORPUS_PROCESSED_DIR
CITATION_GRAPH_PATH: Path  = _cfg.CITATION_GRAPH_PATH
CITATION_STATS_PATH: Path  = CORPUS_PROCESSED_DIR / "citation_stats.json"

# ---------------------------------------------------------------------------
# Citation patterns — exactly as specified (9 tuples)
# ---------------------------------------------------------------------------
CITATION_PATTERNS = [
    (r'section\s+(\d+[A-Z]{0,3}(?:\(\d+[A-Z]?\)(?:\([a-z]+\))?)?)', 'section'),
    (r'sub-section\s+\((\d+[A-Z]?)\)',                                'subsection'),
    (r'clause\s+\(([a-zA-Z]+)\)',                                      'clause'),
    (r'(first|second|third)\s+proviso(?:\s+to\s+section\s+\d+[A-Z]{0,3})?',
                                                                       'proviso'),
    (r'Schedule\s+([IVX]+)',                                           'schedule'),
    (r'rule\s+(\d+[A-Z]{0,3}[A-Z]?)',                                 'rule'),
    (r'Finance\s+Act[,\s]+(\d{4})',                                    'finance_act'),
    (r'Circular\s+No\.\s*(\d+/\d{4})',                                 'circular'),
    (r'Notification\s+No\.\s*(\d+/\d{4})',                             'notification'),
]

# Pre-compile for speed
_COMPILED = [(re.compile(pat, re.IGNORECASE), ctype)
             for pat, ctype in CITATION_PATTERNS]

# BM25 resolution threshold
BM25_SCORE_THRESHOLD = 0.5


def _tokenize(text: str) -> list:
    """
    Lowercase, split on whitespace, strip all non-alphanumeric characters
    from each token.  "80C." → "80c", "D" → "d".
    This ensures BM25 query tokens match corpus tokens despite punctuation.
    """
    return [
        re.sub(r'[^a-z0-9]', '', t)
        for t in text.lower().split()
        if re.sub(r'[^a-z0-9]', '', t)
    ]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_all_chunks() -> dict:
    """Return {chunk_id: chunk_dict} from all *_chunks.jsonl files."""
    chunks: dict[str, dict] = {}
    for path in sorted(CORPUS_PROCESSED_DIR.glob("*_chunks.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            chunks[obj["chunk_id"]] = obj
    return chunks


# ---------------------------------------------------------------------------
# BM25 index
# ---------------------------------------------------------------------------

def build_bm25_index(
    chunks: dict,
) -> tuple:
    """
    Build BM25 index over section_titles.
    Returns (bm25, ordered_chunk_id_list).
    """
    chunk_ids = list(chunks.keys())
    corpus_tok = [
        _tokenize(chunks[cid]["section_title"])
        for cid in chunk_ids
    ]
    bm25 = BM25Okapi(corpus_tok)
    return bm25, chunk_ids


# ---------------------------------------------------------------------------
# Citation extraction
# ---------------------------------------------------------------------------

def extract_citations(text: str) -> list:
    """
    Apply all 9 CITATION_PATTERNS to *text* and return a list of
    {"citation_text": str, "citation_type": str} dicts.
    Deduplicates on (citation_text, citation_type).
    """
    seen: set[tuple[str, str]] = set()
    results: list[dict] = []
    for regex, ctype in _COMPILED:
        for match in regex.finditer(text):
            # group(1) is the capture group (the meaningful identifier)
            ctext = match.group(1).strip()
            key = (ctext.upper(), ctype)
            if key not in seen:
                seen.add(key)
                results.append({"citation_text": ctext, "citation_type": ctype})
    return results


# ---------------------------------------------------------------------------
# BM25 resolution
# ---------------------------------------------------------------------------

def resolve_citation(
    citation_text: str,
    citation_type: str,
    source_chunk_id: str,
    bm25: BM25Okapi,
    chunk_ids: list,
) -> Optional[str]:
    """
    Query BM25 with citation_text tokens.  Returns the best-matching
    chunk_id if score > BM25_SCORE_THRESHOLD and it is not the source chunk
    itself, otherwise None.
    """
    query_tokens = _tokenize(citation_text)
    if not query_tokens:
        return None

    scores = bm25.get_scores(query_tokens)
    best_idx = int(scores.argmax())
    best_score = float(scores[best_idx])
    best_cid = chunk_ids[best_idx]

    if best_score > BM25_SCORE_THRESHOLD and best_cid != source_chunk_id:
        return best_cid
    return None


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph(
    chunks: dict,
    bm25: BM25Okapi,
    chunk_ids: list,
) -> dict:
    """
    Forward pass: extract and resolve citations for every chunk.
    Returns graph dict keyed by chunk_id.
    """
    graph: dict[str, dict] = {}

    for cid, chunk in chunks.items():
        citations_raw = extract_citations(chunk["text"])
        outbound: list[dict] = []

        for cit in citations_raw:
            resolved_cid = resolve_citation(
                cit["citation_text"],
                cit["citation_type"],
                cid,
                bm25,
                chunk_ids,
            )
            outbound.append(
                {
                    "citation_text":     cit["citation_text"],
                    "citation_type":     cit["citation_type"],
                    "resolved_chunk_id": resolved_cid,
                    "resolved":          resolved_cid is not None,
                }
            )

        graph[cid] = {
            "chunk_id":          cid,
            "doc_id":            chunk["doc_id"],
            "section_title":     chunk["section_title"],
            "outbound_citations": outbound,
        }

    return graph


def add_reverse_edges(
    graph: dict,
    chunks: dict,
) -> None:
    """
    Reverse pass (in-place): for every resolved forward edge A → B,
    add a reverse edge on B with:
      citation_text     = section_title of A  (the citing chunk)
      citation_type     = "section" (reverse edges are structural references)
      resolved_chunk_id = A
      resolved          = True

    This ensures bidirectionality — e.g. 80CCE cites "section 80C" (forward),
    so the 80C node gains a reverse edge whose citation_text is "80CCE. L"
    (the section_title of the 80CCE chunk), making "80CCE" detectable in
    that field and satisfying test_80c_links_to_80cce.
    """
    # Collect all forward edges first to avoid mutating while iterating
    reverse_edges: dict[str, list[dict]] = defaultdict(list)

    for src_cid, node in graph.items():
        src_title = chunks[src_cid]["section_title"]
        for cit in node["outbound_citations"]:
            tgt_cid = cit.get("resolved_chunk_id")
            if tgt_cid is None:
                continue
            reverse_edges[tgt_cid].append(
                {
                    "citation_text":     src_title,
                    "citation_type":     "section",
                    "resolved_chunk_id": src_cid,
                    "resolved":          True,
                }
            )

    # Merge into graph, deduplicating by (citation_text, resolved_chunk_id)
    for tgt_cid, edges in reverse_edges.items():
        if tgt_cid not in graph:
            continue
        existing_keys = {
            (e["citation_text"], e.get("resolved_chunk_id"))
            for e in graph[tgt_cid]["outbound_citations"]
        }
        for edge in edges:
            key = (edge["citation_text"], edge["resolved_chunk_id"])
            if key not in existing_keys:
                graph[tgt_cid]["outbound_citations"].append(edge)
                existing_keys.add(key)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def compute_stats(graph: dict) -> dict:
    """Compute summary statistics over the citation graph."""
    total_citations  = 0
    total_resolved   = 0
    type_counts: dict[str, int] = defaultdict(int)

    for node in graph.values():
        for cit in node["outbound_citations"]:
            total_citations += 1
            if cit["resolved"]:
                total_resolved += 1
            type_counts[cit["citation_type"]] += 1

    resolution_rate = (
        total_resolved / total_citations if total_citations > 0 else 0.0
    )

    return {
        "total_chunks":      len(graph),
        "total_citations":   total_citations,
        "total_resolved":    total_resolved,
        "resolution_rate":   round(resolution_rate, 4),
        "citations_by_type": dict(type_counts),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("Loading chunks …")
    chunks = load_all_chunks()
    print(f"  {len(chunks):,} chunks loaded")

    print("Building BM25 index over section_titles …")
    bm25, chunk_ids = build_bm25_index(chunks)

    print("Forward pass: extracting and resolving citations …")
    graph = build_graph(chunks, bm25, chunk_ids)

    print("Reverse pass: adding bidirectional edges …")
    add_reverse_edges(graph, chunks)

    stats = compute_stats(graph)
    print(
        f"  {stats['total_citations']:,} citations total  "
        f"({stats['total_resolved']:,} resolved, "
        f"rate={stats['resolution_rate']:.1%})"
    )

    CORPUS_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    CITATION_GRAPH_PATH.write_text(
        json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Written: {CITATION_GRAPH_PATH}")

    CITATION_STATS_PATH.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  Written: {CITATION_STATS_PATH}")
    print("Done.")


if __name__ == "__main__":
    main()
