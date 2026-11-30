"""Code-first adaptation of retrieved recipes to the user's pantry."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import pandas as _pd

from dish_groups import ingredient_importance
from ingredient_utils import normalize_text


DEFAULT_STAPLES = {"salt", "water", "cooking oil"}
OPTIONAL_STAPLES = {"black pepper", "sugar"}
CONDIMENTS = {
    "soy sauce", "vinegar", "coconut vinegar", "palm vinegar", "fish sauce",
    "oyster sauce", "tomato sauce", "ketchup", "worcestershire sauce",
}
PROTEINS = {"egg", "pork", "pork belly", "chicken", "beef", "fish", "shrimp", "tofu"}
VEGETABLES = {
    "onion", "garlic", "tomato", "potato", "carrot", "cabbage", "eggplant",
    "string beans", "spinach", "pepper",
}
SIMPLE_DISH_BASES = {
    "egg", "rice", "noodles", "potato", "pork", "pork belly", "chicken",
    "beef", "fish", "shrimp", "tofu",
}

# Kept as a compatibility table: demo and prompt code both use the same
# substitutions, and cards only expose swaps whose replacement is owned.
SUBSTITUTIONS = {
    "annatto": "achuete",
    "annatto oil": "achuete",
    "annatto seed": "achuete",
    "palm vinegar": "coconut vinegar",
    "calamansi": "lemon",
    "calamansi juice": "lemon",
    "coconut vinegar": "vinegar",
    "lemongrass": "bay leaf",
    "margarine": "butter",
    "brown sugar": "white sugar",
    "whole chicken": "chicken",
    "bay leaf": "oregano",
    "black pepper": "white pepper",
    "bird's eye chili": "red pepper flakes",
    "lemon": "calamansi",
}


def get_staples(
    *,
    include_pepper: bool = False,
    include_sugar: bool = False,
    extra: Iterable[str] = (),
    allergens: Iterable[str] = (),
) -> set[str]:
    """Return canonical pantry staples, excluding any allergen."""
    staples = set(DEFAULT_STAPLES)
    if include_pepper:
        staples.add("black pepper")
    if include_sugar:
        staples.add("sugar")
    staples.update(str(item).strip().lower() for item in extra if str(item).strip())
    staples.difference_update(str(item).strip().lower().replace("_", " ") for item in allergens)
    return {item for item in staples if item}


def detect_strict(text: str) -> bool:
    """Detect requests that mean the pantry is exhaustive."""
    lowered = str(text).lower()
    patterns = (
        r"\bonly have\b",
        r"\byun lang\b",
        r"\bito lang\b",
        r"\blamang\b",
        r"\bkailangan lang\b",
        r"\bhindi lang\b",
        r"\bwalang iba\b",
        r"\bwala nang iba\b",
        r"\bonly\b.{0,20}\b(?:ingredient|item|thing)s?\b",
    )
    return any(re.search(pattern, lowered) for pattern in patterns)


def _row_tokens(row: object) -> set[str]:
    if not isinstance(row, _pd.Series):
        return set()
    for column in ("canonical_ingredients", "ingredient_list", "ingredient_names", "canon_list"):
        value = row.get(column, None)
        if isinstance(value, str):
            items = value.split("|") if "|" in value else [value]
        else:
            try:
                items = list(value)
            except (TypeError, AttributeError):
                continue
        found = {str(item).strip().lower().replace("_", " ") for item in items if str(item).strip()}
        if found:
            return found
    return set()


def _canonical(text: str, lookup: dict | None) -> list[str]:
    if not text:
        return []
    if lookup is None:
        return [item.strip().lower().replace("_", " ") for item in re.split(r"[,;|]", text) if item.strip()]
    found, _ = normalize_text(text, lookup)
    return [item.replace("_", " ") for item in found]


def _generic_step(ingredient: str, main_ingredient: str) -> str | None:
    """Return a conservative, quantity-free instruction for known ingredient types."""
    if ingredient in CONDIMENTS and main_ingredient:
        return (
            f"Add the {ingredient} and let it simmer with the "
            f"{main_ingredient} until the sauce thickens."
        )
    if ingredient in PROTEINS:
        finish = "until set" if ingredient == "egg" else "until cooked through"
        return f"Cook the {ingredient} in cooking oil {finish}."
    if ingredient in VEGETABLES:
        return f"Cook the {ingredient} in cooking oil until tender."
    return None


def _normalized_parents(parents: dict | None) -> dict[str, str]:
    return {
        str(child).strip().lower().replace("_", " "):
        str(parent).strip().lower().replace("_", " ")
        for child, parent in (parents or {}).items()
    }


def _natural_list(items: Sequence[str]) -> str:
    if len(items) < 2:
        return ", ".join(items)
    if len(items) == 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _adapted_steps(
    instructions: str,
    usable: Sequence[str],
    staples: set[str],
    lookup: dict | None,
    parents: dict[str, str],
) -> tuple[list[str], list[int], list[str], list[str]]:
    """Keep safe relevant steps in recipe order and fill ingredient coverage."""
    original = [step.strip() for step in instructions.split("|") if step.strip()]
    allowed = set(usable) | staples
    selected: list[str] = []
    finish_steps: list[str] = []
    covered: set[str] = set()
    allowed_ingredient = lambda item: (
        item in allowed or parents.get(item) in allowed
    )
    for step in original:
        mentions = set(_canonical(step, lookup))
        if any(not allowed_ingredient(item) for item in mentions):
            continue
        prep_or_finish = bool(
            re.match(
                r"(?i)^\s*(?:cut|wash|clean|trim|taste|season|serve|plate|"
                r"remove|rest)\b",
                step,
            )
        ) and not re.search(r"(?i)\bwith\b", step)
        is_finish = bool(
            re.match(
                r"(?i)^\s*(?:taste|season|serve|plate|remove|rest)\b",
                step,
            )
        )
        if not mentions and is_finish:
            finish_steps.append(step)
            continue
        recognized_allowed = {
            item if item in allowed else parents[item]
            for item in mentions
            if allowed_ingredient(item)
        }
        if recognized_allowed or (not mentions and prep_or_finish):
            selected.append(step)
            covered.update(recognized_allowed)

    non_staples = set(usable) - staples
    missing_coverage = sorted(non_staples - covered)
    main_ingredient = next(
        (item for item in usable if item not in staples and item not in CONDIMENTS),
        "",
    )
    trusted_indexes: list[int] = []
    unsupported: list[str] = []
    generated_ingredients: list[str] = []
    for ingredient in missing_coverage:
        generated = _generic_step(ingredient, main_ingredient)
        if generated is None:
            unsupported.append(ingredient)
            continue
        selected.append(generated)
        covered.add(ingredient)
        trusted_indexes.append(len(selected) - 1)
        generated_ingredients.append(ingredient)

    has_prep = any(
        re.match(r"(?i)^\s*(?:prepare|cut|wash|clean|trim)\b", step)
        for step in selected
    )
    if len(selected) < 3 and usable and not has_prep:
        primary = main_ingredient or usable[0]
        selected.insert(0, f"Prepare the {primary} for cooking.")
        trusted_indexes = [index + 1 for index in trusted_indexes]

    selected.extend(finish_steps)
    has_finish = bool(finish_steps) or any(
        re.match(r"(?i)^\s*(?:taste|season|serve|plate|remove|rest)\b", step)
        for step in selected
    )
    if len(selected) < 3 and usable and not has_finish:
        selected.append("Taste and season with salt, then serve.")
        trusted_indexes.append(len(selected) - 1)

    if len(selected) > 6:
        keep_finishes = [
            step for step in selected
            if re.match(r"(?i)^\s*(?:taste|season|serve|plate|remove|rest)\b", step)
        ]
        keep_finishes = keep_finishes[-1:]
        selected = selected[: 6 - len(keep_finishes)] + keep_finishes
        trusted_indexes = [index for index in trusted_indexes if index < len(selected)]

    final_coverage = {
        item if item in allowed else parents[item]
        for step in selected
        for item in _canonical(step, lookup)
        if allowed_ingredient(item)
    }
    unsupported.extend(sorted(non_staples - final_coverage - set(unsupported)))
    trusted_indexes = [index for index in trusted_indexes if index < len(selected)]
    return selected, trusted_indexes, unsupported, generated_ingredients


def build_simple_pantry_card(
    pantry: Sequence[str],
    *,
    staples: Iterable[str] = (),
    allergens: Iterable[str] = (),
) -> dict | None:
    """Build a standalone simple dish only from recognized cookable pantry bases."""
    staple_set = {str(item).strip().lower().replace("_", " ") for item in staples}
    allergen_set = {str(item).strip().lower().replace("_", " ") for item in allergens}
    usable = sorted({
        str(item).strip().lower().replace("_", " ")
        for item in pantry
        if str(item).strip()
    } - staple_set - allergen_set)
    primary = next((item for item in usable if item in SIMPLE_DISH_BASES), None)
    if primary is None:
        return None

    cook_step = _generic_step(primary, primary)
    if cook_step is None:
        return None
    steps = [
        f"Prepare the {primary} for cooking.",
        cook_step,
        "Taste and season with salt, then serve.",
    ]
    return {
        "adapted_name": f"Simple {primary} dish",
        "usable_ingredients": usable,
        "steps": steps,
        "trusted_step_indexes": [0, 1, 2],
        "dropped_ingredients": [],
        "upgrade_ingredients": [],
        "affected_steps": [],
        "adaptation_note": (
            f"This is a simple {primary} dish made from your ingredients and staples, "
            "not the retrieved reference recipe."
        ),
        "pantry_substitutes": [],
        "cookability_tier": 1,
        "strict": True,
        "_missing": [],
    }


def cookability_tier(
    row: object,
    pantry: Sequence[str],
    *,
    staples: Iterable[str] = (),
    allergens: Iterable[str] = (),
    parents: dict | None = None,
) -> int:
    """Classify whether a row needs no, minor, or core missing ingredients."""
    pantry_set = {str(item).strip().lower().replace("_", " ") for item in pantry}
    staples_set = {str(item).strip().lower().replace("_", " ") for item in staples}
    allergen_set = {str(item).strip().lower().replace("_", " ") for item in allergens}
    usable_set = (pantry_set | staples_set) - allergen_set
    parent_map = _normalized_parents(parents)
    missing = {
        item for item in _row_tokens(row)
        if item not in usable_set and parent_map.get(item) not in usable_set
    }
    missing = {item for item in missing if item not in allergen_set}
    if not missing:
        return 1
    if any(ingredient_importance(item) >= 3.0 for item in missing):
        return 3
    return 2


def rank_cookability(
    candidates: Sequence[object],
    pantry: Sequence[str],
    *,
    strict: bool = False,
    staples: Iterable[str] = (),
    allergens: Iterable[str] = (),
    parents: dict | None = None,
) -> list[dict]:
    """Order by tier, then fewest canonical ingredients and existing candidate order."""
    ranked: list[dict] = []
    for original_index, candidate in enumerate(candidates):
        row = candidate
        score = None
        if isinstance(candidate, tuple) and len(candidate) == 2:
            row, score = candidate
        tier = cookability_tier(
            row, pantry, staples=staples, allergens=allergens, parents=parents
        )
        if strict and tier == 3:
            continue
        pantry_set = {str(x).lower().replace("_", " ") for x in pantry} | set(staples)
        parent_map = _normalized_parents(parents)
        missing_count = sum(
            1 for item in _row_tokens(row)
            if item not in pantry_set and parent_map.get(item) not in pantry_set
        )
        ranked.append({
            "row": row,
            "score": score,
            "cookability_tier": tier,
            "ingredient_count": len(_row_tokens(row)),
            "missing_count": max(0, missing_count),
            "original_index": original_index,
        })
    ranked.sort(
        key=lambda item: (
            item["cookability_tier"],
            item["missing_count"],
            item["ingredient_count"],
            item["original_index"],
        )
    )
    if not ranked:
        # Strict mode with only Tier 3 candidates still returns the best one,
        # but it must remain explicitly marked as heavily adapted.
        for original_index, candidate in enumerate(candidates):
            row = candidate
            score = None
            if isinstance(candidate, tuple) and len(candidate) == 2:
                row, score = candidate
            ranked.append({
                "row": row,
                "score": score,
                "cookability_tier": 3,
                "ingredient_count": len(_row_tokens(row)),
                "missing_count": len(_row_tokens(row)),
                "original_index": original_index,
            })
        ranked.sort(key=lambda item: (item["ingredient_count"], item["missing_count"], item["original_index"]))
    return ranked


def build_adapted_card(
    row: object,
    pantry: Sequence[str],
    *,
    lookup: dict | None = None,
    staples: Iterable[str] = (),
    allergens: Iterable[str] = (),
    parents: dict | None = None,
    strict: bool = False,
) -> dict:
    """Build the code-derived answer card; no LLM wording is involved."""
    pantry_set = {str(item).strip().lower().replace("_", " ") for item in pantry}
    staple_set = {str(item).strip().lower().replace("_", " ") for item in staples}
    allergen_set = {str(item).strip().lower().replace("_", " ") for item in allergens}

    original_name = str(row.get("recipe_name", "")) if isinstance(row, _pd.Series) else ""
    row_tokens = _row_tokens(row)
    parent_map = _normalized_parents(parents)
    owned = pantry_set | staple_set
    usable = sorted({
        item if item in owned else parent_map[item]
        for item in row_tokens
        if (item in owned or parent_map.get(item) in owned)
        and item not in allergen_set
        and parent_map.get(item) not in allergen_set
    })
    missing = sorted({
        item for item in row_tokens
        if item not in owned and parent_map.get(item) not in owned
        and item not in allergen_set
    })
    dropped = list(missing)
    allowed_variants = sorted({
        item for item in row_tokens
        if item not in owned and parent_map.get(item) in owned
        and item not in allergen_set
    })
    dropped_core = [item for item in dropped if ingredient_importance(item) >= 3.0]

    pantry_substitutes = []
    for missing_item in dropped:
        replacement = SUBSTITUTIONS.get(missing_item)
        if replacement and replacement in pantry_set:
            pantry_substitutes.append({
                "missing": missing_item,
                "replacement": replacement,
            })

    if dropped_core:
        adapted_name = f"Adapted {original_name}"
    elif dropped:
        adapted_name = f"{original_name} (simplified)"
    else:
        adapted_name = original_name

    instructions = str(row.get("instructions", "") if isinstance(row, _pd.Series) else "")
    steps = [step.strip() for step in instructions.split("|") if step.strip()]
    affected_steps = []
    for number, step in enumerate(steps[:8], start=1):
        step_tokens = set(_canonical(step, lookup)) if lookup is not None else set()
        if row_tokens & step_tokens & set(dropped):
            affected_steps.append(number)

    tier = cookability_tier(
        row,
        pantry,
        staples=staple_set,
        allergens=allergen_set,
        parents=parents,
    )
    (
        adapted_steps,
        trusted_step_indexes,
        unsupported_steps,
        generated_ingredients,
    ) = _adapted_steps(
        instructions,
        usable,
        staple_set,
        lookup,
        parent_map,
    )
    if unsupported_steps:
        tier = 3

    if (
        "pork" in usable
        and "soy sauce" in usable
        and any("adobo" in item for item in original_name.lower().split())
        and dropped
    ):
        adapted_name = "Soy-braised pork"

    if unsupported_steps:
        adaptation_note = (
            "Heavily adapted: the reference steps do not cover "
            + _natural_list(unsupported_steps)
            + ", so use the simpler pantry-only path."
        )
    elif tier == 3 and dropped:
        adaptation_note = (
            f"Heavily adapted: this version skips {_natural_list(dropped)} from the "
            f"reference recipe; it's now {adapted_name}."
        )
    elif dropped:
        dropped_text = _natural_list(dropped)
        if adapted_name == "Soy-braised pork":
            adaptation_note = (
                f"This version skips {dropped_text}, so it's a soy-braised pork "
                f"rather than a classic {original_name}."
            )
        else:
            adaptation_note = (
                f"This version skips {dropped_text} from the reference recipe; "
                f"it's now {adapted_name}."
            )
        if generated_ingredients:
            adaptation_note += (
                f" A simple step covers {_natural_list(generated_ingredients)}."
            )
    elif generated_ingredients:
        adaptation_note = (
            f"A simple step covers {_natural_list(generated_ingredients)} so each usable "
            "ingredient appears in the method."
        )
    elif tier == 1:
        adaptation_note = "This version uses your ingredients and keeps the reference dish's main ingredients."
    else:
        adaptation_note = "This version uses your ingredients and adapts the reference method."

    swapped_missing = {
        item["missing"] for item in pantry_substitutes
    }
    upgrade_ingredients = [
        item for item in dropped
        if item not in staple_set and item not in allergen_set
        and item not in swapped_missing
        and ingredient_importance(item) < 3.0
    ]

    return {
        "adapted_name": adapted_name,
        "usable_ingredients": usable,
        "allowed_ingredient_variants": allowed_variants,
        "ingredient_parents": parent_map,
        "steps": adapted_steps,
        "trusted_step_indexes": trusted_step_indexes,
        "unsupported_steps": unsupported_steps,
        "dropped_ingredients": dropped,
        "upgrade_ingredients": upgrade_ingredients,
        "affected_steps": affected_steps,
        "adaptation_note": adaptation_note,
        "pantry_substitutes": pantry_substitutes,
        "cookability_tier": tier,
        "strict": bool(strict),
        "_missing": missing,
    }


def validate_adapted_output(
    text: str,
    card: dict,
    pantry: Sequence[str],
    *,
    staples: Iterable[str] = (),
    lookup: dict | None = None,
) -> tuple[bool, list[str]]:
    """Check for ingredient names outside the card/pantry/staples allowance."""
    if not text:
        return False, ["empty answer"]

    usable = {str(item).lower().replace("_", " ") for item in card.get("usable_ingredients", ())}
    pantry_set = {str(item).lower().replace("_", " ") for item in pantry}
    staple_set = {str(item).lower().replace("_", " ") for item in staples}
    substitutions = {
        str(item["replacement"]).lower().replace("_", " ")
        for item in card.get("pantry_substitutes", ())
    }
    allowed_variants = {
        str(item).lower().replace("_", " ")
        for item in card.get("allowed_ingredient_variants", ())
    }
    parent_map = _normalized_parents(card.get("ingredient_parents"))
    allowed = usable | pantry_set | staple_set | substitutions | allowed_variants

    cleaned = str(text)
    cleaned = re.sub(
        r"(?im)^I don't have a recipe that uses[^.\n]*\.[^\n]*(?:\n|$)",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?is)\[UPGRADE\].*$", "", cleaned)
    cleaned = re.sub(r"(?im)^Optional upgrade:?\s*.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^Next time, you could add\s+.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^What changed:\s*.*$", "", cleaned)
    cleaned = re.sub(r"(?im)^\[CHANGED\]\s*.*$", "", cleaned)
    cleaned = re.sub(
        r"(?im)^(?:Unrecognized tokens?|I didn't recognize)[^.\n]*\.\s*$",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?im)^\[(?:NAME|USE|STEPS|CHANGED)\]\s*$", "", cleaned)
    cleaned = re.sub(r"(?im)^(?:Dish name|Name|You'll use|Numbered steps|Steps|What changed):?\s*", "", cleaned)

    if lookup is not None:
        canonical_mentions, _ = normalize_text(cleaned, lookup)
        violations = sorted({
            item.replace("_", " ")
            for item in canonical_mentions
            if item.replace("_", " ") not in allowed
            and parent_map.get(item.replace("_", " ")) not in allowed
        })
    else:
        violations = []

    step_text = cleaned
    marker = re.search(r"(?is)\[STEPS\](.*?)(?=\[(?:CHANGED|UPGRADE)\]|$)", str(text))
    if marker:
        step_text = marker.group(1)
    elif re.search(r"(?im)^Steps:\s*$", str(text)):
        step_text = re.split(r"(?im)^Steps:\s*$", str(text), maxsplit=1)[-1]
    step_text = re.split(
        r"(?im)^(?:What changed:|Next time, you could add\s)",
        step_text,
        maxsplit=1,
    )[0]
    step_mentions, _ = normalize_text(step_text, lookup) if lookup is not None else ([], [])
    step_mentions = [
        item.replace("_", " ")
        if item.replace("_", " ") in allowed
        else parent_map.get(item.replace("_", " "), item.replace("_", " "))
        for item in step_mentions
    ]
    usable_non_staples = usable - staple_set
    trusted_indexes = set(card.get("trusted_step_indexes", ()))
    trusted_mentions = {
        parent_map.get(item.replace("_", " "), item.replace("_", " "))
        for index in trusted_indexes
        for item in (
            _canonical(card.get("steps", [])[index], lookup)
            if index < len(card.get("steps", ())) else []
        )
    }
    uncovered = sorted(usable_non_staples - set(step_mentions) - trusted_mentions)
    violations.extend(f"uncovered ingredient: {item}" for item in uncovered)
    return not violations, sorted(set(violations))
