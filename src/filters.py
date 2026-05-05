"""Tiny dietary/allergen exclusion lists."""

DIET_EXCLUDE = {
    "vegan": {
        "butter", "ghee", "milk", "buttermilk", "yogurt", "cream", "heavy_cream",
        "sour_cream", "cheese", "parmesan", "pecorino", "mozzarella", "ricotta",
        "cheddar", "egg", "honey", "chicken", "beef", "pork", "fish",
    },
    "vegetarian": {"chicken", "beef", "pork", "fish", "bacon", "shrimp"},
    "gluten_free": {"flour", "all_purpose_flour", "whole_wheat_flour", "wheat", "pasta", "bread"},
    "nut_free": {"almond", "almond_flour", "almond_milk", "peanut", "cashew", "walnut", "pecan"},
    "dairy_free": {
        "butter", "ghee", "milk", "buttermilk", "yogurt", "cream", "heavy_cream",
        "sour_cream", "cheese", "parmesan", "pecorino", "mozzarella", "ricotta", "cheddar",
    },
}


def allowed(token: str, diets: list[str] | None) -> bool:
    if not diets:
        return True
    for d in diets:
        if token in DIET_EXCLUDE.get(d, set()):
            return False
    return True
