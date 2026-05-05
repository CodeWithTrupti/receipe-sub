"""Public API: get_substitutes(ingredient, context, diet, top_k)."""
from pathlib import Path
from gensim.models import Word2Vec
try:
    from gensim.models import FastText  # noqa
except ImportError:
    FastText = None

from filters import allowed
from preprocess import normalize_ingredient

ROOT = Path(__file__).parent.parent
MODEL_PATH = ROOT / "models" / "ingredient_w2v.model"

_model_cache = None


def _load():
    """Load model — auto-detects Word2Vec or FastText."""
    global _model_cache
    if _model_cache is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. Run: python src/train_w2v.py"
            )
        try:
            _model_cache = Word2Vec.load(str(MODEL_PATH))
        except Exception:
            if FastText is None:
                raise
            _model_cache = FastText.load(str(MODEL_PATH))
    return _model_cache


def _is_near_duplicate(a: str, b: str) -> bool:
    """Filter 'butter' vs 'unsalted_butter' style duplicates."""
    return a in b.split("_") or b in a.split("_")


def get_substitutes(
    ingredient: str,
    context: str | None = None,
    top_k: int = 5,
    diet: list[str] | None = None,
    use_rerank: bool = False,
) -> list[tuple[str, float]]:
    """Return ranked (ingredient, score) substitutes."""
    model = _load()
    key = normalize_ingredient(ingredient) or ingredient.lower().strip()
    if key not in model.wv:
        # try simple fallback: split underscores and pick the first known token
        for part in key.split("_"):
            if part in model.wv:
                key = part
                break
        else:
            return []

    # over-fetch then filter
    candidates = model.wv.most_similar(key, topn=top_k * 6)
    out: list[tuple[str, float]] = []
    for cand, score in candidates:
        if _is_near_duplicate(key, cand):
            continue
        if not allowed(cand, diet):
            continue
        out.append((cand, score))

    if use_rerank and context:
        from rerank import rerank
        out = rerank(key, out, context)

    return out[:top_k]


if __name__ == "__main__":
    import sys
    target = sys.argv[1] if len(sys.argv) > 1 else "butter"
    ctx = sys.argv[2] if len(sys.argv) > 2 else None
    print(f"\nSubstitutes for: {target}  (context={ctx!r})")
    for name, score in get_substitutes(target, context=ctx, use_rerank=bool(ctx)):
        print(f"  {name:25s}  {score:.3f}")
