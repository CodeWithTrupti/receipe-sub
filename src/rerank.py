"""Optional sentence-transformer re-ranking by recipe context.

Lazy-loaded so the basic Word2Vec path works even without the model installed."""
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


def _cos(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def rerank(original: str, candidates: list[tuple[str, float]],
           context: str, alpha: float = 0.5) -> list[tuple[str, float]]:
    """Blend Word2Vec score with sentence-similarity of candidate-substituted context.

    alpha: weight on context score (0 = w2v only, 1 = context only)."""
    if not context:
        return candidates
    m = _model()
    base_sentence = f"{context}. uses {original.replace('_', ' ')}."
    base_vec = m.encode(base_sentence, normalize_embeddings=True)
    rescored = []
    for cand, w2v_score in candidates:
        cand_sentence = f"{context}. uses {cand.replace('_', ' ')}."
        v = m.encode(cand_sentence, normalize_embeddings=True)
        ctx_score = _cos(base_vec, v)
        blended = (1 - alpha) * w2v_score + alpha * ctx_score
        rescored.append((cand, blended))
    rescored.sort(key=lambda x: x[1], reverse=True)
    return rescored
