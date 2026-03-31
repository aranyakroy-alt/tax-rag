"""
Retrieval pipeline test suite
Run: python -m pytest tests/test_retrieval.py -v
"""
import json, sys, pytest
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

def test_reranker_regime_signal_from_content():
    """
    Cross-encoder must score 115BAC-containing chunks higher than
    80C chunks when the query is a new regime user situation.
    Tests actual cross-encoder behaviour on real corpus content.
    """
    from retrieval.reranker import rerank
    from corpus.index_store import load_chunks

    chunks = load_chunks()

    # Find chunks containing 115BAC in text or context_header
    s115bac = [
        k for k, v in chunks.items()
        if "115BAC" in v.get("text", "")
        or "115BAC" in v.get("context_header", "")
    ]

    # Find chunks for Section 80C — old regime deduction
    s80c = [
        k for k, v in chunks.items()
        if "80C" in v.get("section_title", "")
        and "80CCE" not in v.get("section_title", "")
        and "80CCD" not in v.get("section_title", "")
    ]

    if not s115bac:
        pytest.fail(
            "No chunks containing '115BAC' found in corpus. "
            "New regime content is missing — regime boundary cannot be tested. "
            "Check IT_ACT_2025 chunking."
        )

    if not s80c:
        pytest.skip("No 80C chunks found — skip")

    situation = (
        "I am a salaried employee earning ₹15 lakhs. "
        "I am filing under the new tax regime for FY 2025-26. "
        "I have PPF and LIC investments of ₹1.5 lakhs."
    )

    # Take one from each set and rerank against the new regime situation
    candidates = s115bac[:2] + s80c[:2]
    ranked = rerank(situation, candidates, chunks, top_n=len(candidates))

    top_chunk = ranked[0]["chunk_id"]
    assert top_chunk in s115bac, (
        f"REGIME BOUNDARY FAILED: Cross-encoder ranked an 80C chunk "
        f"above 115BAC content for a new regime user.\n"
        f"Top chunk: {top_chunk}\n"
        f"Top chunk section: {chunks[top_chunk].get('section_title', 'unknown')}\n"
        f"Expected: one of {s115bac[:2]}"
    )

    print(f"  Regime boundary: 115BAC content ranks above 80C ✅")
    print(f"  Top chunk: {chunks[top_chunk].get('section_title', 'unknown')}")
    print(f"  Scores: {[(r['chunk_id'][:30], round(r['score'], 3)) for r in ranked]}")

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
