"""Ingredient normalization: raw recipe ingredient strings -> clean tokens."""
from __future__ import annotations
import re
from pathlib import Path

UNITS = {
    "cup", "cups", "tbsp", "tablespoon", "tablespoons", "tsp", "teaspoon",
    "teaspoons", "oz", "ounce", "ounces", "lb", "lbs", "pound", "pounds",
    "g", "gram", "grams", "kg", "ml", "l", "liter", "litre", "pinch",
    "dash", "clove", "cloves", "slice", "slices", "can", "cans", "package",
    "packages", "pkg", "stick", "sticks", "piece", "pieces", "small",
    "medium", "large", "inch", "inches",
}
ADJECTIVES = {
    "fresh", "dried", "chopped", "minced", "sliced", "diced", "ground",
    "crushed", "grated", "shredded", "peeled", "cooked", "raw", "boneless",
    "skinless", "whole", "halved", "quartered", "softened", "melted",
    "frozen", "canned", "unsalted", "salted", "hot", "cold", "warm", "ripe",
    "extra", "virgin", "low", "fat", "free", "lean", "thin", "thick",
}
STOPWORDS = UNITS | ADJECTIVES | {"of", "to", "taste", "and", "or", "with", "for"}

NUM_RE = re.compile(r"[\d¼-¾⅐-⅞/.,-]+")
PAREN_RE = re.compile(r"\([^)]*\)")
NONALPHA_RE = re.compile(r"[^a-z\s]")


def normalize_ingredient(raw: str) -> str:
    """Reduce 'one (1) cup chopped fresh onions' -> 'onion'."""
    s = raw.lower()
    s = PAREN_RE.sub(" ", s)
    s = NUM_RE.sub(" ", s)
    s = NONALPHA_RE.sub(" ", s)
    tokens = [t for t in s.split() if t and t not in STOPWORDS and len(t) > 1]
    # crude singularization
    tokens = [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in tokens]
    return "_".join(tokens) if tokens else ""


def normalize_recipe(ingredients: list[str]) -> list[str]:
    out = []
    for ing in ingredients:
        n = normalize_ingredient(ing)
        if n:
            out.append(n)
    return out


def build_corpus(recipes: list[list[str]], out_path: Path) -> None:
    """Write one normalized recipe per line; tokens space-separated."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in recipes:
            tokens = normalize_recipe(r)
            if len(tokens) >= 2:
                f.write(" ".join(tokens) + "\n")


if __name__ == "__main__":
    from sample_data import SAMPLE_RECIPES
    out = Path(__file__).parent.parent / "data" / "clean_ingredients.txt"
    build_corpus(SAMPLE_RECIPES, out)
    print(f"Wrote corpus to {out}")
