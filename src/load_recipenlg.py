"""Load RecipeNLG (or any CSV with an 'ingredients' column) and build the corpus.

Usage:
  1. Download dataset from https://recipenlg.cs.put.poznan.pl/  (or Kaggle)
     Place CSV at  data/recipes.csv   (column 'ingredients' as JSON list or string)
  2. python src/load_recipenlg.py  [--limit 100000]
  3. python src/train_w2v.py --fasttext
  4. python eval/evaluate.py 5
"""
from __future__ import annotations
import sys, ast, json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
from preprocess import build_corpus  # noqa: E402

CSV = ROOT / "data" / "recipes.csv"
OUT = ROOT / "data" / "clean_ingredients.txt"


def parse_ing_field(val) -> list[str]:
    """RecipeNLG stores ingredients as a stringified Python list."""
    if isinstance(val, list):
        return val
    if not isinstance(val, str):
        return []
    s = val.strip()
    for parser in (json.loads, ast.literal_eval):
        try:
            out = parser(s)
            if isinstance(out, list):
                return [str(x) for x in out]
        except Exception:
            pass
    return [line for line in s.splitlines() if line.strip()]


def main(limit: int | None = None) -> None:
    if not CSV.exists():
        sys.exit(f"Missing {CSV}. Download RecipeNLG and place CSV there.")
    print(f"Reading {CSV} ...")
    df = pd.read_csv(CSV, usecols=lambda c: c.lower() in {"ingredients"}, nrows=limit)
    col = [c for c in df.columns if c.lower() == "ingredients"][0]
    recipes = [parse_ing_field(v) for v in df[col].tolist()]
    recipes = [r for r in recipes if r]
    print(f"Parsed {len(recipes)} recipes")
    build_corpus(recipes, OUT)
    print(f"Wrote corpus -> {OUT}")


if __name__ == "__main__":
    lim = None
    if "--limit" in sys.argv:
        lim = int(sys.argv[sys.argv.index("--limit") + 1])
    main(lim)
