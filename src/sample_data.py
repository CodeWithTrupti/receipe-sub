"""Synthetic recipe corpus — programmatically generated so Word2Vec has enough
co-occurrence signal to learn meaningful ingredient embeddings without needing
to download RecipeNLG. For real-world quality, swap in a real dataset."""
from __future__ import annotations
import itertools, random

random.seed(42)

# Ingredient groups. Members of the same group are interchangeable in similar
# contexts -> Word2Vec should pull them close together.
FATS_BAKING   = ["butter", "margarine", "coconut oil", "vegetable oil", "shortening"]
FATS_SAVORY   = ["olive oil", "avocado oil", "canola oil", "sesame oil", "ghee"]
DAIRY_LIQUID  = ["milk", "buttermilk", "almond milk", "soy milk", "oat milk"]
DAIRY_RICH    = ["heavy cream", "coconut cream", "sour cream", "yogurt", "creme fraiche"]
SWEETENERS    = ["sugar", "brown sugar", "honey", "maple syrup", "agave"]
FLOURS        = ["all purpose flour", "whole wheat flour", "almond flour", "oat flour", "spelt flour"]
CHEESES       = ["parmesan", "pecorino", "mozzarella", "ricotta", "cheddar", "feta"]
PROTEINS      = ["chicken", "beef", "pork", "tofu", "tempeh", "lentils", "chickpeas", "fish"]
HERBS_FRESH   = ["basil", "cilantro", "parsley", "mint", "oregano", "thyme"]
ALLIUMS       = ["onion", "garlic", "shallot", "leek"]
ACIDS         = ["lemon", "lime", "vinegar"]
SPICES_CURRY  = ["cumin", "turmeric", "coriander", "garam masala", "curry powder"]

CONTEXT_BAKE_SWEET = ["egg", "vanilla", "baking powder"]
CONTEXT_BAKE_SAVORY = ["egg", "salt", "baking powder"]
CONTEXT_PASTA = ["pasta", "tomato"]
CONTEXT_CURRY = ["ginger", "tomato", "rice"]
CONTEXT_STIRFRY = ["soy sauce", "ginger", "rice"]
CONTEXT_SALAD = ["cucumber", "tomato", "olive oil"]
CONTEXT_STEW = ["potato", "carrot", "celery", "stock"]


def _mk(*groups: list[str], extras: list[str] = (), n: int = 80) -> list[list[str]]:
    """Generate n recipes by sampling one item from each group + fixed extras."""
    out = []
    for _ in range(n):
        row = [random.choice(g) for g in groups] + list(extras)
        random.shuffle(row)
        out.append(row)
    return out


SAMPLE_RECIPES: list[list[str]] = []

# Sweet baking: fat + sweetener + flour + bake context
SAMPLE_RECIPES += _mk(FATS_BAKING, SWEETENERS, FLOURS, extras=CONTEXT_BAKE_SWEET, n=120)
# Savory baking / breads
SAMPLE_RECIPES += _mk(FATS_BAKING, FLOURS, DAIRY_LIQUID, extras=CONTEXT_BAKE_SAVORY, n=80)
# Pancakes / batters: dairy_liquid + flour + sweetener
SAMPLE_RECIPES += _mk(DAIRY_LIQUID, FLOURS, SWEETENERS, extras=["egg", "baking powder"], n=80)
# Creamy desserts
SAMPLE_RECIPES += _mk(DAIRY_RICH, SWEETENERS, extras=["chocolate", "vanilla"], n=60)
# Pasta with cheese
SAMPLE_RECIPES += _mk(CHEESES, FATS_SAVORY, ALLIUMS, HERBS_FRESH, extras=CONTEXT_PASTA, n=100)
# Curry: fat_savory + protein + curry spices + dairy_rich
SAMPLE_RECIPES += _mk(FATS_SAVORY, PROTEINS, SPICES_CURRY, DAIRY_RICH, ALLIUMS, extras=CONTEXT_CURRY, n=120)
# Stir-fry
SAMPLE_RECIPES += _mk(FATS_SAVORY, PROTEINS, ALLIUMS, extras=CONTEXT_STIRFRY, n=80)
# Salad / dip with dairy_rich + herb + acid
SAMPLE_RECIPES += _mk(DAIRY_RICH, HERBS_FRESH, ACIDS, ALLIUMS, extras=CONTEXT_SALAD, n=80)
# Stew with protein
SAMPLE_RECIPES += _mk(PROTEINS, ALLIUMS, FATS_SAVORY, extras=CONTEXT_STEW, n=80)
# Herb-tomato-cheese
SAMPLE_RECIPES += _mk(HERBS_FRESH, CHEESES, ALLIUMS, extras=["tomato", "olive oil"], n=60)
