"""
retrieval/graph_traverser.py — Citation graph BFS traversal
=============================================================
Starting from a set of seed chunk_ids (already retrieved), follows outbound
citation edges in the citation graph to find related chunks that may not have
scored well in hybrid retrieval.

Function
--------
traverse_citations(
    retrieved_chunk_ids,   # list of seed chunk_ids
    citation_graph,        # dict loaded from citation_graph.json
    max_depth=2,           # maximum BFS hop depth from any seed
    max_additional_chunks=10,  # hard cap on NEW chunks added (not seeds)
) -> list[str]
    Returns the union of seed chunk_ids PLUS up to max_additional_chunks
    newly discovered chunk_ids, in discovery order.

Algorithm
---------
BFS from all seeds simultaneously (multi-source BFS).
Visited set is seeded with all starting chunk_ids so they are never
re-added as "new" chunks.
At each level, for each frontier node, follow all resolved outbound
citation edges. Any target not yet visited is added to the next frontier
and counted against the additional-chunk budget.
Loop terminates when:
  - max_depth levels exhausted, OR
  - additional-chunk budget reaches max_additional_chunks, OR
  - frontier is empty (no more edges to follow)

Cyclic graphs are safe: the visited set prevents re-queuing any node.

Citation graph format (from corpus/processed/citation_graph.json)
------------------------------------------------------------------
{
  "<chunk_id>": {
    "section_title": "...",
    "outbound_citations": [
      {
        "citation_text": "section 80C",
        "resolved_chunk_id": "<chunk_id> | null",
        ...
      },
      ...
    ]
  },
  ...
}
"""

from typing import List, Dict, Optional
from collections import deque


def traverse_citations(
    retrieved_chunk_ids: List[str],
    citation_graph: Dict,
    max_depth: int = 2,
    max_additional_chunks: int = 10,
) -> List[str]:
    """
    BFS citation traversal from seed chunks.

    Parameters
    ----------
    retrieved_chunk_ids   : list of chunk_ids already retrieved (seeds)
    citation_graph        : dict mapping chunk_id → node with outbound_citations
    max_depth             : maximum hop depth from any seed node
    max_additional_chunks : hard cap on new (non-seed) chunks to add

    Returns
    -------
    list of chunk_ids: seeds + newly discovered chunks (order: seeds first,
    then BFS discovery order). Total length ≤ len(seeds) + max_additional_chunks.
    """
    seeds = list(retrieved_chunk_ids)

    # visited tracks everything we've ever queued — seeds included
    # so they are never added again even if cited by traversed nodes
    visited: set = set(seeds)

    # result list preserves order: seeds first, then new discoveries
    result: List[str] = list(seeds)

    # additional budget
    added = 0

    if max_depth <= 0 or max_additional_chunks <= 0:
        return result

    # BFS queue: (chunk_id, depth_so_far)
    # Multi-source: all seeds start at depth 0
    queue: deque = deque((cid, 0) for cid in seeds)

    while queue:
        if added >= max_additional_chunks:
            break

        chunk_id, depth = queue.popleft()

        if depth >= max_depth:
            continue

        node = citation_graph.get(chunk_id)
        if node is None:
            continue

        for edge in node.get("outbound_citations", []):
            target = edge.get("resolved_chunk_id")
            if not target or target == "null":
                continue
            if target in visited:
                continue

            # New chunk — consume one unit of budget
            visited.add(target)
            result.append(target)
            added += 1

            if added >= max_additional_chunks:
                break

            # Queue for further traversal if we haven't hit max_depth
            if depth + 1 < max_depth:
                queue.append((target, depth + 1))

    return result
