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
