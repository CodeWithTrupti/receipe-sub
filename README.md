# Ingredient Substitution Suggester

Suggests substitutes for an ingredient by analyzing food-related text. Word2Vec
trained on recipe ingredient lists captures the distributional intuition that
ingredients appearing in similar recipe contexts tend to be interchangeable.
Optional sentence-transformer re-ranking lets the user condition on a recipe
context (e.g. "chocolate chip cookies" vs "chicken curry").

## Quick start

```bash
pip install -r requirements.txt

# 1. build the corpus from the built-in tiny sample
python src/preprocess.py

# 2. train Word2Vec
python src/train_w2v.py

# 3. query from the CLI
python src/substitute.py butter
python src/substitute.py butter "chocolate chip cookies"

# 4. or launch the Streamlit demo
streamlit run app.py
```

## Using a real dataset

Replace the tiny `sample_data.SAMPLE_RECIPES` with RecipeNLG (Kaggle / HF).
Load it into a `list[list[str]]` of raw ingredient strings and pass to
`preprocess.build_corpus`. Bump `vector_size=100`, `min_count=5` in
`train_w2v.py`.

## Layout
- `src/preprocess.py` — strips quantities/units, normalizes ingredient names
- `src/sample_data.py` — built-in mini corpus
- `src/train_w2v.py` — trains and saves the embedding model
- `src/substitute.py` — public `get_substitutes()` API + CLI
- `src/rerank.py` — sentence-transformer context re-ranker
- `src/filters.py` — vegan / gf / dairy-free exclusion lists
- `app.py` — Streamlit UI
