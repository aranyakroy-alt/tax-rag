# Retrieval Benchmark Results

## Configuration Summary

| Config | Embedding | Reranker |
|---|---|---|
| A: MiniLM+CE     | all-MiniLM-L6-v2 (384-dim)         | Cross-encoder baseline |
| B: MiniLM+MaxSim | all-MiniLM-L6-v2 (384-dim)         | MaxSim multi-query     |
| C: BGE+MaxSim    | BAAI/bge-large-en-v1.5 (1024-dim)  | MaxSim multi-query     |
| D: Dual+MaxSim   | MiniLM + BGE-large (both)          | MaxSim multi-query     |

## Recall Results

| GD     |     A: MiniLM+CE | B: MiniLM+MaxSim |    C: BGE+MaxSim |   D: Dual+MaxSim |
|--------|------------------|------------------|------------------|------------------|
| GD_001 |           0.0000 |           0.3333 |           0.3333 |           0.3333 |
| GD_002 |           0.0000 |           0.0000 |           0.0000 |           0.0000 |
| GD_003 |           0.0000 |           0.0000 |           0.0000 |           0.0000 |
| GD_004 |           0.5000 |           0.5000 |           0.5000 |           0.5000 |
| GD_005 |           0.0000 |           0.0000 |           0.0000 |           0.0000 |
| GD_006 |           0.0000 |           0.5000 |           0.5000 |           0.5000 |
| GD_007 |           0.0000 |           0.5000 |           0.5000 |           0.5000 |
| GD_008 |           0.3333 |           0.3333 |           0.3333 |           0.3333 |
| GD_009 |           0.0000 |           0.0000 |           0.0000 |           1.0000 |
| GD_010 |           0.5000 |           0.0000 |           0.0000 |           0.0000 |
|--------|------------------|------------------|------------------|------------------|
| **MACRO** | **0.1333** | **0.2167** | **0.2167** | **0.3167** |

## Latency Results (ms)

| Config | Mean | Median | p95 | Min | Max |
|---|---|---|---|---|---|
| A: MiniLM+CE | 14204 | 11774 | 34584 | 10476 | 34584 |
| B: MiniLM+MaxSim | 13153 | 12477 | 18601 | 11041 | 18601 |
| C: BGE+MaxSim | 13054 | 12805 | 16220 | 11619 | 16220 |
| D: Dual+MaxSim | 14260 | 12671 | 25032 | 11529 | 25032 |

## Key Findings

- **Best config**: `D: Dual+MaxSim` — macro recall 0.3167
- **Improvement over baseline**: +137.5%
- Baseline macro recall: 0.1333