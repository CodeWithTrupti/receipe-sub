"""Top-K accuracy and MRR evaluation over eval/pairs.json."""
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))

from substitute import get_substitutes  # noqa: E402

PAIRS_FILE = Path(__file__).parent / "pairs.json"


def evaluate(top_k: int = 5):
    pairs = json.loads(PAIRS_FILE.read_text(encoding="utf-8"))["pairs"]
    hits, total, mrr_sum = 0, 0, 0.0
    print(f"{'ingredient':22s} {'hit':5s} {'rank':>5s}  predictions")
    print("-" * 80)
    for ing, expected in pairs.items():
        preds = [p for p, _ in get_substitutes(ing, top_k=top_k)]
        rank = 0
        for i, p in enumerate(preds, 1):
            if p in expected:
                rank = i
                break
        hits += int(rank > 0)
        mrr_sum += (1.0 / rank) if rank else 0.0
        total += 1
        rank_str = str(rank) if rank else "-"
        print(f"{ing:22s} {'YES' if rank else 'no ':5s} {rank_str:>5s}  {preds}")
    print("-" * 80)
    print(f"Top-{top_k} accuracy: {hits}/{total} = {hits/total:.1%}")
    print(f"Mean Reciprocal Rank: {mrr_sum/total:.3f}")


if __name__ == "__main__":
    k = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    evaluate(k)
