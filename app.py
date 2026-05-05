"""Streamlit demo: ingredient -> ranked substitutes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from substitute import get_substitutes
from filters import DIET_EXCLUDE

st.set_page_config(page_title="Ingredient Substituter", page_icon="🍳")
st.title("🍳 Ingredient Substitution Suggester")
st.caption("Word2Vec on recipe ingredient lists + optional context re-ranking")

ingredient = st.text_input("Ingredient", value="butter")
context = st.text_area("Recipe context (optional)",
                       placeholder="e.g. chocolate chip cookies, or paste a recipe")
diets = st.multiselect("Dietary filters", options=list(DIET_EXCLUDE.keys()))
use_rerank = st.checkbox("Use context re-ranker (slower, needs sentence-transformers)",
                        value=bool(context))
top_k = st.slider("How many suggestions", 3, 15, 5)

if st.button("Suggest substitutes"):
    try:
        results = get_substitutes(
            ingredient,
            context=context or None,
            top_k=top_k,
            diet=diets or None,
            use_rerank=use_rerank,
        )
        if not results:
            st.warning("No substitutes found. Is the ingredient in the training vocab?")
        else:
            st.table({"substitute": [r[0] for r in results],
                      "score":      [round(r[1], 3) for r in results]})
    except FileNotFoundError as e:
        st.error(str(e))
