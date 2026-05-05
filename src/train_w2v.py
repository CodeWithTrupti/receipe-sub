"""Train Word2Vec or FastText on the normalized recipe corpus.

Pass --fasttext to use FastText (subword model — handles unseen ingredients)."""
from pathlib import Path
import sys
from gensim.models import Word2Vec, FastText

ROOT = Path(__file__).parent.parent
CORPUS = ROOT / "data" / "clean_ingredients.txt"
MODEL_PATH = ROOT / "models" / "ingredient_w2v.model"


def load_sentences(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8") as f:
        return [line.strip().split() for line in f if line.strip()]


def train(corpus_path: Path = CORPUS, model_path: Path = MODEL_PATH,
          use_fasttext: bool = False):
    sentences = load_sentences(corpus_path)
    print(f"Loaded {len(sentences)} recipes  (algo={'FastText' if use_fasttext else 'Word2Vec'})")
    cls = FastText if use_fasttext else Word2Vec
    model = cls(
        sentences=sentences,
        vector_size=64,
        window=10,
        min_count=1,
        sg=1,            # skip-gram
        epochs=80,
        workers=4,
        seed=42,
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(model_path))
    print(f"Saved model -> {model_path}  (vocab={len(model.wv)})")
    return model


if __name__ == "__main__":
    train(use_fasttext="--fasttext" in sys.argv)
