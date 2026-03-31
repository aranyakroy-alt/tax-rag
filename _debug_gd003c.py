"""
Debug script: capture GD_003 answer text and show regime_checker result.
Prints the FULL answer and the paragraph-by-paragraph analysis.
"""
import importlib.util as _ilu
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)
sys.path.insert(0, str(ROOT))

from corpus.index_store import load_chunks
from conversation.entity_extractor import extract_entities
from conversation.clarity_agent import get_next_action
from retrieval.decomposer import decompose
from retrieval.hybrid_search import multi_query_search
from retrieval.graph_traverser import traverse_citations
from retrieval.reranker import rerank
from reasoning.tangible_synth import synthesise
from reasoning.reasoning_agent import reason
from evaluation.regime_checker import (
    _is_excluded, _section_mentioned, OLD_REGIME_ONLY,
    _paragraph_contains_exclusion, _is_section_list_paragraph,
)
from golden_dataset import GOLDEN_DATASET

CHUNKS_STORE = load_chunks()
CITATION_GRAPH = json.loads(
    (ROOT / "corpus" / "processed" / "citation_graph.json").read_text()
)

gd = next(g for g in GOLDEN_DATASET if g["id"] == "GD_003")
situation = gd["situation"]
bd = gd.get("blocking_dimensions", {})

entity_map = extract_entities(situation)
for dim, val in bd.items():
    if entity_map.get(dim) is None and val not in (None, "ambiguous", "any"):
        entity_map[dim] = val

asked_dims = []
for _ in range(3):
    action = get_next_action(entity_map, situation, 0, asked_dims)
    if action["action"] == "proceed":
        break
    dim = action["dimension"]
    asked_dims.append(dim)
    entity_map[dim] = bd.get(dim) or "unknown"

print(f"entity_map: {entity_map}\n")

sub_queries = decompose(situation, entity_map)
candidates = multi_query_search(sub_queries)
seed_ids = [c["chunk_id"] for c in candidates]
traversed = traverse_citations(seed_ids, CITATION_GRAPH, max_depth=2, max_additional_chunks=10)
ranked = rerank(situation, traversed, CHUNKS_STORE, top_n=6)

has_intangible = any(sq.get("type") == "intangible" for sq in sub_queries)
if has_intangible:
    result_raw = reason(situation, entity_map, ranked, CHUNKS_STORE, sub_queries)
    answer_text = (result_raw.get("reasoning", "") + " " + result_raw.get("conclusion", "")).strip()
else:
    result_raw = synthesise(situation, entity_map, ranked, CHUNKS_STORE, sub_queries)
    answer_text = result_raw.get("answer", "")

print("=" * 70)
print("ANSWER TEXT:")
print("=" * 70)
print(answer_text)
print()

print("=" * 70)
print("REGIME ANALYSIS:")
print("=" * 70)
paragraphs = re.split(r'\n\s*\n', answer_text)
print(f"Total paragraphs: {len(paragraphs)}")
print()

for section in OLD_REGIME_ONLY:
    if _section_mentioned(section, answer_text):
        print(f"\n>>> Section {section} is mentioned in answer")
        is_ok = _is_excluded(section, answer_text)
        print(f"    _is_excluded => {is_ok}  ({'OK' if is_ok else 'VIOLATION'})")
        # Show which paragraphs contain it
        for i, para in enumerate(paragraphs):
            pattern = r'\b' + re.escape(section) + r'\b'
            if re.search(pattern, para, re.IGNORECASE):
                has_excl = _paragraph_contains_exclusion(para)
                is_list = _is_section_list_paragraph(para)
                print(f"    Para[{i}]: has_exclusion={has_excl}, is_list={is_list}")
                print(f"    >>> {repr(para[:200])}")
                if i > 0:
                    prev = paragraphs[i-1]
                    print(f"    Prev para exclusion: {_paragraph_contains_exclusion(prev)}")
                    print(f"    >>> prev: {repr(prev[:200])}")
