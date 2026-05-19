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
    chunks_store=None,     # optional chunk metadata (enables header expansion)
) -> list[str]
    Returns the union of seed chunk_ids PLUS up to max_additional_chunks
    newly discovered chunk_ids, in discovery order.

Sequential window expansion (header chunks)
-------------------------------------------
Structural CHAPTER header chunks (e.g. "CHAPTER VIA") have:
  - No citation graph edges (they're not cited and don't cite)
  - Text that is just a chapter heading — no actionable legal content
  - BUT they are semantically similar to queries about "Chapter VI-A deductions"
    so they rank highly in retrieval

When such a chunk is a seed, we automatically expand its next 5 sequential
neighbors by incrementing the numeric suffix of the chunk_id. This brings
the actual sections under that chapter into the candidate pool.

Example: IT_ACT_1961_0712 (CHAPTER VIA header) → also add 0713, 0714, 0715,
0716, 0717 — which contain §80A, §80AB, §80AC etc.
"""

import re
from typing import Dict, List, Optional
from collections import deque


def _is_structural_header(chunk_id: str, chunks_store: Optional[Dict]) -> bool:
    """
    Returns True if the chunk is a structural chapter/part header that contains
    no substantive legal content — only a chapter/part heading.
    """
    if chunks_store is None:
        return False
    chunk = chunks_store.get(chunk_id)
    if chunk is None:
        return False
    title = chunk.get("section_title", "")
    text  = chunk.get("text", "").strip()
    # Structural headers: section_title is CHAPTER/PART/SCHEDULE plus
    # text is very short (< 120 words) or starts with the chapter title itself
    if not (title.startswith("CHAPTER") or title.startswith("PART") or title.startswith("SCHEDULE")):
        return False
    word_count = len(text.split())
    if word_count < 120:
        return True
    # Also treat as header if text literally starts with the same chapter keyword
    text_upper = text[:30].upper()
    if text_upper.startswith("CHAPTER") or text_upper.startswith("PART "):
        return True
    return False


def _sequential_neighbors(chunk_id: str, chunks_store: Dict, window: int = 6) -> List[str]:
    """
    Given a chunk_id like 'IT_ACT_1961_0712', return the next `window` sequential
    chunk_ids: 'IT_ACT_1961_0713', ..., 'IT_ACT_1961_0718' — only those that
    actually exist in chunks_store.
    """
    # Split at last underscore-separated numeric suffix
    m = re.match(r'^(.+_)(\d+)$', chunk_id)
    if not m:
        return []
    prefix, num_str = m.group(1), m.group(2)
    width = len(num_str)
    num   = int(num_str)
    neighbors = []
    for offset in range(1, window + 1):
        neighbor_id = f"{prefix}{(num + offset):0{width}d}"
        if neighbor_id in chunks_store:
            neighbors.append(neighbor_id)
    return neighbors


def traverse_citations(
    retrieved_chunk_ids: List[str],
    citation_graph: Dict,
    max_depth: int = 2,
    max_additional_chunks: int = 10,
    chunks_store: Optional[Dict] = None,
) -> List[str]:
    """
    BFS citation traversal from seed chunks, with sequential window expansion
    for structural header chunks that lack citation edges.

    Parameters
    ----------
    retrieved_chunk_ids   : list of chunk_ids already retrieved (seeds)
    citation_graph        : dict mapping chunk_id → node with outbound_citations
    max_depth             : maximum hop depth from any seed node
    max_additional_chunks : hard cap on new (non-seed) chunks to add
    chunks_store          : optional chunk metadata dict — enables header expansion

    Returns
    -------
    list of chunk_ids: seeds + newly discovered chunks (order: seeds first,
    then BFS discovery order). Total length ≤ len(seeds) + max_additional_chunks.
    """
    seeds = list(retrieved_chunk_ids)

    # visited tracks everything we've ever queued — seeds included
    visited: set = set(seeds)
    result: List[str] = list(seeds)
    added = 0

    if max_depth <= 0 or max_additional_chunks <= 0:
        return result

    # BFS queue: (chunk_id, depth_so_far)
    queue: deque = deque((cid, 0) for cid in seeds)

    while queue:
        if added >= max_additional_chunks:
            break

        chunk_id, depth = queue.popleft()

        if depth >= max_depth:
            continue

        # ── Sequential window expansion for structural headers ─────────────
        # Header chunks have no citation edges — instead expand their sequential
        # neighbors which contain the actual sections under that chapter.
        if chunks_store and _is_structural_header(chunk_id, chunks_store):
            for neighbor in _sequential_neighbors(chunk_id, chunks_store, window=6):
                if neighbor not in visited:
                    visited.add(neighbor)
                    result.append(neighbor)
                    added += 1
                    if added >= max_additional_chunks:
                        break
                    # Also BFS from neighbors (depth + 1) for their citations
                    if depth + 1 < max_depth:
                        queue.append((neighbor, depth + 1))
            continue   # headers have no citation edges, skip citation BFS

        # ── Standard citation BFS ──────────────────────────────────────────
        node = citation_graph.get(chunk_id)
        if node is None:
            continue

        for edge in node.get("outbound_citations", []):
            target = edge.get("resolved_chunk_id")
            if not target or target == "null":
                continue
            if target in visited:
                continue

            visited.add(target)
            result.append(target)
            added += 1

            if added >= max_additional_chunks:
                break

            if depth + 1 < max_depth:
                queue.append((target, depth + 1))

    return result
