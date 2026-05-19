"""
trace_pipeline.py — Full pipeline trace runner
===============================================
Run with:
    python3 trace_pipeline.py

Traces every layer for a given situation:
  1. Entity extraction
  2. Decomposition (sub-queries)
  3. Hypothesis generation
  4. Query merge
  5. Retrieval (candidates)
  6. Regime gate
  7. Citation graph traversal
  8. Rerank
  9. Verification
 10. Second-pass (if triggered)
 11. Synthesis (answer + citations)
"""

import importlib.util as _ilu
import json
import textwrap
import time
from pathlib import Path
from typing import List

# ── bootstrap ─────────────────────────────────────────────────────────────
ROOT  = Path(__file__).parent
_spec = _ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
_cfg  = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_cfg)

# ── ANSI colours ──────────────────────────────────────────────────────────
RESET  = "\033[0m"
BOLD   = "\033[1m"
CYAN   = "\033[96m"
YELLOW = "\033[93m"
GREEN  = "\033[92m"
RED    = "\033[91m"
GREY   = "\033[90m"
BLUE   = "\033[94m"
MAGENTA= "\033[95m"

def _hdr(step: int, title: str, colour: str = CYAN):
    print(f"\n{colour}{BOLD}{'━'*70}")
    print(f"  STEP {step}  ─  {title}")
    print(f"{'━'*70}{RESET}")

def _kv(key: str, val, indent: int = 2):
    prefix = " " * indent
    if isinstance(val, list):
        if not val:
            print(f"{prefix}{BOLD}{key}{RESET}: (empty)")
        else:
            print(f"{prefix}{BOLD}{key}{RESET}:")
            for item in val:
                print(f"{prefix}  • {item}")
    elif isinstance(val, dict):
        print(f"{prefix}{BOLD}{key}{RESET}:")
        for k, v in val.items():
            print(f"{prefix}  {k}: {v}")
    else:
        wrapped = textwrap.fill(str(val), width=90, subsequent_indent=prefix + "  ")
        print(f"{prefix}{BOLD}{key}{RESET}: {wrapped}")

def _section_bar(covered: List[str], missing: List[str]):
    for s in covered:
        print(f"  {GREEN}✓ {s}{RESET}")
    for s in missing:
        print(f"  {RED}✗ {s}{RESET}")


# ── situation to trace ─────────────────────────────────────────────────────
SITUATIONS = [
    {
        "label": "GD_009 — NPS employer contribution deduction",
        "text": (
            "I work for a private company. My employer contributes ₹1.2 lakhs "
            "per year to my NPS account (Tier-I). I am under the new tax regime. "
            "Can I claim this as a deduction?"
        ),
    },
    {
        "label": "GD_010 — NRI 120-day / deemed residency",
        "text": (
            "I am an Indian citizen working in Dubai. "
            "I visited India for 130 days this year. "
            "My Indian income from rent and interest is ₹20 lakhs. "
            "Am I a tax resident of India?"
        ),
    },
    {
        "label": "Custom — enter your own",
        "text": None,
    },
]


def pick_situation() -> str:
    print(f"\n{BOLD}Choose a situation to trace:{RESET}")
    for i, s in enumerate(SITUATIONS):
        print(f"  [{i+1}] {s['label']}")
    print(f"  [{len(SITUATIONS)}] Enter custom situation")
    while True:
        try:
            choice = int(input("\nChoice: ").strip())
            if 1 <= choice <= len(SITUATIONS):
                break
        except ValueError:
            pass
        print("  Invalid choice, try again.")

    chosen = SITUATIONS[choice - 1]
    if chosen["text"] is None:
        text = input("Enter situation: ").strip()
    else:
        text = chosen["text"]
    return text


# ── main trace ─────────────────────────────────────────────────────────────
def trace(situation_text: str):
    print(f"\n{MAGENTA}{BOLD}{'═'*70}")
    print(f"  PIPELINE TRACE")
    print(f"{'═'*70}{RESET}")
    _kv("Situation", situation_text)

    # ── 1. Entity extraction ───────────────────────────────────────────────
    _hdr(1, "Entity Extraction", CYAN)
    t0 = time.perf_counter()
    from conversation.entity_extractor import extract_entities
    entity_map = extract_entities(situation_text)
    elapsed = (time.perf_counter() - t0) * 1000
    _kv("entity_map", entity_map)
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 2. Decomposition ───────────────────────────────────────────────────
    _hdr(2, "Decomposer — sub-queries", CYAN)
    t0 = time.perf_counter()
    from retrieval.decomposer import decompose
    sub_queries = decompose(situation_text, entity_map)
    elapsed = (time.perf_counter() - t0) * 1000
    for i, sq in enumerate(sub_queries, 1):
        print(f"  {BOLD}[{i}]{RESET} type={sq.get('type','?'):12}  "
              f"hint={sq.get('section_hint','—'):12}  "
              f"query={sq.get('query','')[:70]}")
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 3. Hypothesis generation ───────────────────────────────────────────
    _hdr(3, "Hypothesis Generator", YELLOW)
    t0 = time.perf_counter()
    from retrieval.hypothesis_generator import generate_hypothesis, merge_queries
    hypothesis = generate_hypothesis(situation_text, entity_map)
    elapsed = (time.perf_counter() - t0) * 1000

    _kv("intent",            hypothesis.get("intent", ""))
    _kv("confidence",        hypothesis.get("confidence", ""))
    _kv("expected_sections", hypothesis.get("expected_sections", []))
    _kv("keywords",          hypothesis.get("keywords", []))
    print(f"\n  {BOLD}Hypothesis text:{RESET}")
    for line in textwrap.wrap(hypothesis.get("hypothesis", ""), width=86):
        print(f"    {line}")
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    hyp_queries = hypothesis.get("retrieval_queries", [])
    print(f"\n  {BOLD}Hypothesis retrieval queries ({len(hyp_queries)}):{RESET}")
    for i, hq in enumerate(hyp_queries, 1):
        print(f"  {BOLD}[H{i}]{RESET} type={hq.get('type','?'):12}  "
              f"hint={hq.get('section_hint','—'):12}  "
              f"query={hq.get('query','')[:70]}")

    # ── 4. Query merge ─────────────────────────────────────────────────────
    _hdr(4, "Query Merge (decomposer + hypothesis)", CYAN)
    all_queries = merge_queries(sub_queries, hypothesis)
    print(f"  Decomposer queries:  {len(sub_queries)}")
    print(f"  Hypothesis queries:  {len(hyp_queries)}")
    print(f"  After dedup/merge:   {BOLD}{len(all_queries)}{RESET}")
    print()
    for i, q in enumerate(all_queries, 1):
        src = "HYP" if q.get("_source") == "hypothesis" else "DEC"
        print(f"  {BOLD}[{i}]{RESET} [{src}] type={q.get('type','?'):12}  "
              f"hint={q.get('section_hint','—'):12}  "
              f"query={q.get('query','')[:65]}")

    # ── 5. Retrieval ───────────────────────────────────────────────────────
    _hdr(5, "Dual-encoder Retrieval  [per-query × per-encoder]", CYAN)
    t0 = time.perf_counter()
    from retrieval.dual_encoder_search import (
        dual_multi_query_search,
        _dense_ranked_minilm, _dense_ranked_bge, _bm25_ranked,
        _get_indexes, DENSE_TOP_K, SPARSE_TOP_K,
    )

    _, _, _, _, _chunk_meta = _get_indexes()

    def _title(cid):
        return _chunk_meta.get(cid, {}).get("section_title", cid)[:35]

    NON_ANCHOR_QUERIES = [q for q in all_queries if not q.get("anchor")]
    ANCHOR_QUERIES     = [q for q in all_queries if q.get("anchor")]

    per_query_hits: dict = {}  # cid -> set of query indices that hit it

    print(f"\n  {BOLD}{'─'*66}{RESET}")
    for qi, sq in enumerate(NON_ANCHOR_QUERIES, 1):
        query = sq.get("query", "")
        hint  = sq.get("section_hint", "—")
        qtype = sq.get("type", "?")
        src   = "[HYP]" if sq.get("_source") == "hypothesis" else "[DEC]"
        print(f"\n  {BOLD}Q{qi:02d} {src} [{qtype}]  hint={hint}{RESET}")
        print(f"       query: {GREY}{query[:80]}{RESET}")

        dk = DENSE_TOP_K
        sk = SPARSE_TOP_K
        minilm_ids = _dense_ranked_minilm(query, dk)
        bge_ids    = _dense_ranked_bge(query, dk)
        bm25_ids   = _bm25_ranked(query, sk)

        minilm_set = set(minilm_ids[:5])
        bge_set    = set(bge_ids[:5])
        bm25_set   = set(bm25_ids[:5])
        overlap    = minilm_set & bge_set

        print(f"       {BLUE}MiniLM top-5 :{RESET} " +
              "  ".join(f"§{_title(c)}" for c in minilm_ids[:5]))
        print(f"       {MAGENTA}BGE    top-5 :{RESET} " +
              "  ".join(f"§{_title(c)}" for c in bge_ids[:5]))
        print(f"       {YELLOW}BM25   top-5 :{RESET} " +
              "  ".join(f"§{_title(c)}" for c in bm25_ids[:5]))
        if overlap:
            print(f"       {GREEN}Both encoders agree:{RESET} " +
                  "  ".join(f"§{_title(c)}" for c in overlap))

        # Track which queries hit each chunk
        for cid in set(minilm_ids[:dk]) | set(bge_ids[:dk]) | set(bm25_ids[:sk]):
            per_query_hits.setdefault(cid, set()).add(qi)

    print(f"\n  {BOLD}{'─'*66}{RESET}")

    # Chunks hit by 3+ queries (high confidence)
    multi_hit = sorted(
        [(cid, qs) for cid, qs in per_query_hits.items() if len(qs) >= 3],
        key=lambda x: -len(x[1])
    )
    if multi_hit:
        print(f"\n  {GREEN}{BOLD}High-confidence chunks (hit by ≥3 queries):{RESET}")
        for cid, qs in multi_hit[:10]:
            print(f"    §{_title(cid):38}  ← queries {sorted(qs)}")

    # Now run the full merged search
    candidates = dual_multi_query_search(all_queries)
    elapsed = (time.perf_counter() - t0) * 1000

    anchors  = [c for c in candidates if c.get("anchor")]
    regulars = [c for c in candidates if not c.get("anchor")]
    print(f"\n  {BOLD}After RRF merge:{RESET}  {len(candidates)} candidates total  "
          f"({len(regulars)} regular + {len(anchors)} anchor)")
    sections_retrieved = sorted(set(c.get("section_title","?").split(".")[0].strip()
                                    for c in candidates))
    _kv("Unique sections in pool", sections_retrieved)
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 6. Regime gate ─────────────────────────────────────────────────────
    _hdr(6, "Regime Gate", CYAN)
    regime_val = entity_map.get("tax_regime", "")
    print(f"  regime = {BOLD}{regime_val!r}{RESET}")

    # We need _anchor_allowed from main — replicate it inline
    OLD_ONLY = getattr(_cfg, "OLD_REGIME_ONLY_SECTIONS", [])
    NEW_ONLY = getattr(_cfg, "NEW_REGIME_ONLY_SECTIONS", [])

    def _anchor_allowed(hint: str, regime: str) -> bool:
        h = hint.upper()
        if regime == "new" and any(h.startswith(s.upper()) for s in OLD_ONLY):
            return False
        if regime == "old" and any(h.startswith(s.upper()) for s in NEW_ONLY):
            return False
        return True

    anchor_candidates = [
        c for c in candidates
        if c.get("anchor") and _anchor_allowed(c.get("section_hint", ""), regime_val)
    ]
    regular_candidates = [c for c in candidates if not c.get("anchor")]
    dropped_anchors    = [c for c in candidates
                          if c.get("anchor") and not _anchor_allowed(c.get("section_hint",""), regime_val)]

    print(f"  Regular candidates passed: {len(regular_candidates)}")
    print(f"  Anchors passed:            {len(anchor_candidates)}")
    if dropped_anchors:
        print(f"  {YELLOW}Anchors dropped (regime gate):{RESET}")
        for a in dropped_anchors:
            print(f"    ✗ {a.get('section_hint')} — blocked for regime={regime_val}")

    # ── 7. Citation graph traversal ────────────────────────────────────────
    _hdr(7, "Citation Graph Traversal", CYAN)
    t0 = time.perf_counter()
    from corpus.index_store import load_chunks
    chunks_store = load_chunks()
    seed_ids  = [c["chunk_id"] for c in regular_candidates]
    traversed = _direct_traverse(seed_ids, chunks_store=chunks_store)
    elapsed = (time.perf_counter() - t0) * 1000
    new_via_graph = len(traversed) - len(seed_ids)

    # Show which seeds were headers and what they expanded to
    from retrieval.graph_traverser import _is_structural_header, _sequential_neighbors
    header_seeds = [cid for cid in seed_ids if _is_structural_header(cid, chunks_store)]
    if header_seeds:
        print(f"  {YELLOW}Header chunks expanded via sequential window:{RESET}")
        for hcid in header_seeds:
            nbrs = [n for n in _sequential_neighbors(hcid, chunks_store, 6) if n in set(traversed)]
            title = chunks_store.get(hcid, {}).get('section_title', '?')
            nbr_titles = ', '.join('§' + chunks_store.get(n, {}).get('section_title', n)[:25] for n in nbrs[:4])
            print(f"    §{title:25} → {nbr_titles}")

    print(f"  Seed chunks:       {len(seed_ids)}")
    print(f"  After traversal:   {BOLD}{len(traversed)}{RESET}  (+{max(0,new_via_graph)} via citation graph / window)")
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 8. Rerank ──────────────────────────────────────────────────────────
    _hdr(8, "MaxSim Reranker", CYAN)
    t0 = time.perf_counter()
    from retrieval.reranker import rerank
    top_n = int(getattr(_cfg, "MAX_FINAL_CHUNKS", 10))
    rerank_query = f"{hypothesis.get('hypothesis', '')} {situation_text}".strip()

    print(f"  {BOLD}Full rerank query:{RESET}")
    for line in textwrap.wrap(rerank_query, width=86, subsequent_indent="    "):
        print(f"    {GREY}{line}{RESET}")

    ranked = rerank(rerank_query, traversed, chunks_store, top_n=top_n, sub_queries=all_queries)

    # Inject anchors
    ranked_ids      = {r["chunk_id"] for r in ranked}
    missing_anchors = [a for a in anchor_candidates if a["chunk_id"] not in ranked_ids]
    if missing_anchors:
        n_inject = min(len(missing_anchors), len(ranked))
        ranked   = ranked[: len(ranked) - n_inject]
        for a in missing_anchors[:n_inject]:
            ranked.append({
                "chunk_id":       a["chunk_id"],
                "score":          0.0,
                "anchor":         True,
                "section_title":  a.get("section_title", ""),
                "text":           a.get("text", ""),
                "context_header": a.get("context_header", ""),
            })

    elapsed = (time.perf_counter() - t0) * 1000
    print(f"\n  {BOLD}Top {len(ranked)} ranked chunks:{RESET}")
    print(f"  {'Rank':4}  {'Score':8}  {'Section':38}  {'Matched sub-query'}")
    print(f"  {'─'*4}  {'─'*8}  {'─'*38}  {'─'*40}")
    for i, r in enumerate(ranked, 1):
        if r.get("anchor"):
            score_str = f"{YELLOW}anchor  {RESET}"
        else:
            score_str = f"{GREEN}{r.get('score',0):8.3f}{RESET}"
        title = r.get("section_title", "?")[:38]
        mq    = r.get("matched_query", "—")[:60]
        print(f"  [{i:2d}]  {score_str}  §{title:38}  \"{GREY}{mq}{RESET}\"")
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 9. Hypothesis verification ─────────────────────────────────────────
    _hdr(9, "Hypothesis Verification", YELLOW)
    from retrieval.hypothesis_verifier import verify, any_unvalidated, get_unvalidated
    verification = verify(hypothesis, ranked)

    expected = hypothesis.get("expected_sections", [])
    summary  = verification.get("summary", {})
    print(f"  Coverage: {BOLD}{verification.get('coverage', 0):.2f}{RESET}")
    print(f"\n  {BOLD}Per-section status:{RESET}")
    for sec in expected:
        v = verification.get(sec, {})
        status = v.get("status", "unvalidated")
        if status == "validated":
            icon = f"{GREEN}✓ VALIDATED  {RESET}"
        elif status == "weak_match":
            icon = f"{YELLOW}~ WEAK MATCH {RESET}"
        else:
            icon = f"{RED}✗ UNVALIDATED{RESET}"
        sm = "✓" if v.get("section_match") else "✗"
        km = "✓" if v.get("keyword_match") else "✗"
        print(f"    {icon}  §{sec:12}  section_match={sm}  keyword_match={km}")

    unvalidated = get_unvalidated(verification)

    # ── 10. Second-pass retrieval ──────────────────────────────────────────
    _hdr(10, "Second-Pass Retrieval", MAGENTA)
    if not any_unvalidated(verification):
        print(f"  {GREEN}No second pass needed — all sections validated or weak-matched.{RESET}")
        second_pass_ids = []
    else:
        print(f"  {YELLOW}Unvalidated sections → triggering second pass:{RESET}")
        _kv("Unvalidated", unvalidated)

        from retrieval.second_pass_retriever import second_pass, _build_queries
        sp_queries = _build_queries(unvalidated, hypothesis)
        print(f"\n  {BOLD}Second-pass queries ({len(sp_queries)}):{RESET}")
        for i, q in enumerate(sp_queries, 1):
            print(f"  [{i}] hint={q.get('section_hint','—'):12}  query={q.get('query','')[:70]}")

        t0 = time.perf_counter()
        existing_ids = {r["chunk_id"] for r in ranked}
        second_pass_ids = second_pass(unvalidated, hypothesis, existing_ids)
        elapsed = (time.perf_counter() - t0) * 1000

        if second_pass_ids:
            print(f"\n  {GREEN}Second pass found {len(second_pass_ids)} new chunk(s):{RESET}")
            for cid in second_pass_ids:
                chunk = chunks_store.get(cid, {})
                print(f"    + {cid}  §{chunk.get('section_title','?')[:40]}")
            # Re-rerank with new chunk IDs added to existing ranked IDs
            all_ids = [r["chunk_id"] for r in ranked] + list(second_pass_ids)
            ranked  = rerank(rerank_query, all_ids, chunks_store,
                             top_n=top_n, sub_queries=all_queries)
            print(f"\n  {BOLD}Final ranked set after second pass ({len(ranked)} chunks):{RESET}")
            for i, r in enumerate(ranked[:5], 1):
                score_str = f"anchor" if r.get("anchor") else f"{r.get('score',0):.3f}"
                print(f"  [{i}] {score_str:8}  §{r.get('section_title','?')[:40]}")
        else:
            print(f"  {RED}Second pass returned no new chunks for: {unvalidated}{RESET}")
        print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── 11. Synthesis ──────────────────────────────────────────────────────
    _hdr(11, "Synthesis", GREEN)
    has_intangible = any(q.get("type") == "intangible" for q in all_queries)
    print(f"  Mode: {BOLD}{'reasoning_agent' if has_intangible else 'tangible_synth'}{RESET}")
    print(f"  Chunks passed to LLM: {len(ranked)}")

    t0 = time.perf_counter()
    if has_intangible:
        from reasoning.reasoning_agent import reason
        result = reason(situation_text, entity_map, ranked, chunks_store,
                        all_queries, verification=verification)
        answer_text = (result.get("reasoning","") + " " + result.get("conclusion","")).strip()
        citations   = result.get("citations", [])
    else:
        from reasoning.tangible_synth import synthesise
        result = synthesise(situation_text, entity_map, ranked, chunks_store,
                            all_queries, verification=verification)
        answer_text = result.get("answer", "")
        citations   = result.get("citations", [])
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"\n  {BOLD}Citations:{RESET}")
    _section_bar(citations, [])
    print(f"\n  {BOLD}Answer (first 600 chars):{RESET}")
    for line in textwrap.wrap(answer_text[:600], width=86):
        print(f"    {line}")
    print(f"  {GREY}({elapsed:.0f} ms){RESET}")

    # ── Final summary ──────────────────────────────────────────────────────
    print(f"\n{MAGENTA}{BOLD}{'═'*70}")
    print(f"  TRACE SUMMARY")
    print(f"{'═'*70}{RESET}")
    print(f"  Decomposer queries  : {len(sub_queries)}")
    print(f"  Hypothesis queries  : {len(hyp_queries)}")
    print(f"  Total merged queries: {len(all_queries)}")
    print(f"  Candidates          : {len(candidates)}")
    print(f"  After traversal     : {len(traversed)}")
    print(f"  Final ranked        : {len(ranked)}")
    print(f"  Hyp. confidence     : {hypothesis.get('confidence','?')}")
    print(f"  Verification cov.   : {verification.get('coverage',0):.2f}")
    print(f"  Second pass chunks  : {len(second_pass_ids) if isinstance(second_pass_ids, list) else '—'}")
    print(f"  Citations           : {citations}")
    print(f"  Expected sections   : {hypothesis.get('expected_sections',[])} {RESET}\n")


# ── traversal helper (in case main._run_traversal doesn't exist) ───────────
def _direct_traverse(seed_ids, chunks_store=None):
    from retrieval.graph_traverser import traverse_citations
    import importlib.util as ilu
    from pathlib import Path
    ROOT  = Path(__file__).parent
    spec  = ilu.spec_from_file_location("_root_config", str(ROOT / "config.py"))
    cfg   = ilu.module_from_spec(spec)
    spec.loader.exec_module(cfg)

    cg_path = ROOT / "corpus" / "processed" / "citation_graph.json"
    citation_graph = json.loads(cg_path.read_text()) if cg_path.exists() else {}
    return traverse_citations(seed_ids, citation_graph, max_depth=2,
                              max_additional_chunks=10, chunks_store=chunks_store)


# ── entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    import warnings
    warnings.filterwarnings("ignore")

    if len(sys.argv) > 1:
        situation_text = " ".join(sys.argv[1:])
    else:
        situation_text = pick_situation()

    trace(situation_text)
