"""Quick MaxSim vs baseline comparison on GD_001 and GD_003."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from evaluation.golden_dataset import get_situation_by_id
from evaluation.metrics import context_recall
import main as p

for gd_id in ["GD_001", "GD_003", "GD_008"]:
    gd = get_situation_by_id(gd_id)
    session = p.new_session()
    results = list(p.run_pipeline_stream(gd["situation"], session))

    result_event = next(e for e in results if e.get("type") == "result")
    step_rerank  = next((e for e in results if e.get("type") == "step"
                         and e.get("step") == "reranking"), {})
    step_decomp  = next((e for e in results if e.get("type") == "step"
                         and e.get("step") == "decomposing"), {})

    answer   = result_event["result"]
    sections = [s["section"] for s in answer.get("applicable_sections", [])]
    # context_recall needs chunk dicts — wrap section strings
    retrieved_as_dicts = [{"section_title": s, "text": s} for s in sections]
    recall   = context_recall(retrieved_as_dicts, gd["correct_sections"])

    print(f"\n{'='*60}")
    print(f"{gd_id}: {gd['situation'][:80]}...")
    print(f"  Decomposed: {step_decomp.get('detail','')[:120]}")
    print(f"  Rerank:     {step_rerank.get('detail','')[:120]}")
    print(f"  Recall:     {recall:.4f}  (correct: {gd['correct_sections']})")
    print(f"  Found:      {sections}")
