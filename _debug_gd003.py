import sys, json; sys.path.insert(0,'.')
from corpus.index_store import load_chunks
from retrieval.decomposer import decompose
from retrieval.hybrid_search import multi_query_search
from retrieval.graph_traverser import traverse_citations
from retrieval.reranker import rerank
from reasoning.tangible_synth import synthesise
from evaluation.regime_checker import check_regime_consistency
import re

CHUNKS_STORE = load_chunks()
GRAPH = json.loads(open('corpus/processed/citation_graph.json').read())

gd003_situation = 'I am salaried at 15 lakhs. I have PPF and LIC investments of 1.5L. My employer offers NPS contribution. I am considering the new tax regime for FY 2025-26.'
em = {'tax_regime':'new','income_type':'salaried','residential_status':'resident'}

qs = decompose(gd003_situation, em)
cands = multi_query_search(qs)
traversed = traverse_citations([c['chunk_id'] for c in cands], GRAPH)
ranked = rerank(gd003_situation, traversed, CHUNKS_STORE, top_n=6)

result = synthesise(gd003_situation, em, ranked, CHUNKS_STORE, qs)
ans = result['answer']

titles = [CHUNKS_STORE[c['chunk_id']]['section_title'] for c in ranked]
score = check_regime_consistency(em, ans, titles)
print('regime_consistency:', score)

if score == 0.0:
    print('\n=== FULL ANSWER ===')
    print(ans)
    print('\n=== 80C PARAGRAPHS ===')
    from evaluation.regime_checker import _paragraph_contains_exclusion
    paras = re.split(r'\n\s*\n', ans)
    for i, para in enumerate(paras):
        if re.search(r'\b80C\b', para, re.IGNORECASE):
            has_excl = _paragraph_contains_exclusion(para)
            print(f'Para {i}: has_excl={has_excl}')
            print(repr(para[:400]))
            print()
