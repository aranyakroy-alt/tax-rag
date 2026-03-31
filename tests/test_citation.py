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
