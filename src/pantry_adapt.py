"""Code-first adaptation of retrieved recipes to the user's pantry."""

from __future__ import annotations

import re
from typing import Iterable, Sequence

import pandas as _pd

from alias_map import parents_map
from dish_groups import ingredient_importance
from ingredient_utils import line_to_phrases, match_canonicals, normalize_text


DEFAULT_STAPLES = {"salt", "water", "cooking oil"}
OPTIONAL_STAPLES = {"black pepper", "sugar"}
_NON_INGREDIENT_RAW_WORDS = set("""
a an the and or to for of with in on from at by into then as if each all some more
extra small medium large bigger biggest half fresh frozen ripe raw cooked boiled
fried chopped sliced diced cut cleaned peeled crushed grated cubed cubes thinly
finely roughly coarsely optional divided softened melted beaten minced mince soaked removed
deveined seeded pounded flaked cored strips strip chunks chunk serving servings
garnish garnishing pcs pc stemmed ends thick thin whole inch lengthwise pieces taste
leaves leaf sized size green red yellow white black brown hot cold dry dried toasted
roasted ground granulated unsalted salted firm soft native chinese thai japanese
filipino italian korean spanish american style use favorite brand similar substitute
oil sauce mixture mix recipe cooking frying flavoring flavor seasoning preferred
leftovers preferably note number see unripe long baby top part parts individually
detached crosswise diagonally julienne length lengths shell shells scales gutted bones
meat neck thigh leg breast wings head tail rind juice pulp seeds seed skin skinless guts
boneless boned bone rib center chops loin large-sized bite bits rings cracked eye birds bird table spoon
tablespoons tablespoon teaspoon teaspoons cup cups package pack pieces piece can cans
bottle bottles jar jars cubes cube stalk stalks bunch bunches stems stem leafs chunks cm mm ounces ounce oz
lb lbs
chunked powdered powder boiling simmering serve serves service juiced moons ng na mga sa nang marinade
ingredient ingredients quarter quarters slice lengthwise unto pepper peppers frozen sauce powder
green red white black sweet on shell freshly table spoon mix chinese flakes juice rock
toasted hot cream sea diagonal lengths beans baby paste frying granulated crosswise
squares pig leg cracked seeds stock hard julienne unsalted package katas unripe stems
birds eye native laurel flavoring seasoning seasoning original similar pop salted
diagonally barbecue frying grains pouches label brand sizes fresh-ground sauteed sautéed
steamed simmered grilled baked roasted slightly strings cobs warm luke kawali carajay
smashed scaled scrubbed washed season but canned brine
""".split())
CONDIMENTS = {
    "soy sauce", "vinegar", "coconut vinegar", "palm vinegar", "fish sauce",
    "oyster sauce", "tomato sauce", "ketchup", "worcestershire sauce",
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


def _unknown_raw_ingredients(row: object, lookup: dict | None) -> list[str]:
    if not isinstance(row, _pd.Series) or lookup is None:
        return []
    raw_lines = row.get("ingredient_lines", None)
    if isinstance(raw_lines, str):
        lines = raw_lines.split("|")
    else:
        try:
            lines = list(raw_lines)
        except (TypeError, AttributeError):
            lines = str(row.get("ingredients", "")).split("|")

    unknown = set()
    raw_canonicals = set()
    for line in lines:
        text = str(line)
        phrases = line_to_phrases(text)
        for parenthetical in re.findall(r"\(([^()]*)\)", text):
            parenthetical_phrases = line_to_phrases(parenthetical)
            if (
                len(parenthetical_phrases) == 1
                and len(parenthetical_phrases[0].split()) == 1
            ):
                phrases.extend(parenthetical_phrases)
        for phrase in phrases:
            matched, unmapped = match_canonicals(phrase, lookup)
            normalized = {
                str(item).strip().lower().replace("_", " ") for item in matched
            }
            raw_canonicals.update(normalized)
            terms = [term for term in unmapped if term not in _NON_INGREDIENT_RAW_WORDS]
            if not normalized and terms:
                unknown.add(" ".join(terms))
    canonical_ingredients = _row_tokens(row)
    parent_map = _normalized_parents(parents_map())
    unknown.update(
        canonical
        for canonical in raw_canonicals
        if canonical not in canonical_ingredients
        and parent_map.get(canonical) not in canonical_ingredients
    )
    return sorted(unknown)


def _canonical(text: str, lookup: dict | None) -> list[str]:
    if not text:
        return []
    if lookup is None:
        return [item.strip().lower().replace("_", " ") for item in re.split(r"[,;|]", text) if item.strip()]
    found, _ = normalize_text(text, lookup)
    return [item.replace("_", " ") for item in found]


def split_reference_sentences(instructions: str) -> list[str]:
    """Split pipe-delimited recipe steps into source-ordered sentences."""
    sentences = []
    for step in str(instructions or "").split("|"):
        sentences.extend(
            sentence.strip()
            for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])", step.strip())
            if sentence.strip()
        )
    return sentences


def _token_variants(token: str) -> list[str]:
    variants = [token]
    if token.endswith("ves") and len(token) > 4:
        variants.append(token[:-3] + "f")
    if token.endswith("ies") and len(token) > 4:
        variants.append(token[:-3] + "y")
    if token.endswith("es") and len(token) > 3:
        variants.append(token[:-2])
    if token.endswith("s") and len(token) > 2:
        variants.append(token[:-1])
    return variants


def _ingredient_spans(text: str, lookup: dict) -> list[tuple[int, int, str]]:
    tokens = list(re.finditer(r"[^\W\d_]+(?:['’][^\W\d_]+)?", text, re.UNICODE))
    spans = []
    index = 0
    max_words = max(
        (
            len(key.replace("_", " ").split())
            for key in lookup
            if not key.startswith("=")
        ),
        default=1,
    )
    while index < len(tokens):
        best = None
        upper = min(len(tokens), index + max_words)
        for end in range(upper, index, -1):
            words = [token.group().lower().replace("’", "'") for token in tokens[index:end]]
            for last in _token_variants(words[-1]):
                key = " ".join([*words[:-1], last])
                if key in lookup and not key.startswith("="):
                    best = (end, lookup[key])
                    break
            if best:
                break
        if not best:
            canonical = _canonical(tokens[index].group(), lookup)
            if len(canonical) == 1:
                best = (index + 1, canonical[0])
        if best:
            end, canonical = best
            spans.append((tokens[index].start(), tokens[end - 1].end(), canonical))
            index = end
        else:
            index += 1
    for match in re.finditer(
        r"\bsoy(?=(?:[- ]calamansi\b|\s+mixture\b))",
        text,
        re.IGNORECASE,
    ):
        spans.append((match.start(), match.end(), "soy sauce"))
    spans = list(dict.fromkeys(spans))
    spans.sort(key=lambda span: span[0])
    return spans


def _normalize_source_spacing(text: str) -> str:
    text = re.sub(r",(?=\S)", ", ", text)
    text = re.sub(r"\bthebelly\b", "the belly", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(tablespoons?|teaspoons?)of\b",
        r"\1 of",
        text,
        flags=re.IGNORECASE,
    )
    return text


def _canonical_in_sentence(text: str, lookup: dict | None) -> list[str]:
    found = _canonical(text, lookup)
    if lookup is not None:
        found.extend(canonical for _, _, canonical in _ingredient_spans(text, lookup))
    return list(dict.fromkeys(found))


_COOKING_VERBS = re.compile(
    r"\b(?:add|bake|boil|braise|broil|brown|cook|deep[\s-]?fry|fry|"
    r"grill|heat|roast|saute|sauté|sear|simmer|steam|stir[\s-]?fry|"
    r"toast)\b",
    re.IGNORECASE,
)
_COOKING_TECHNIQUES = re.compile(
    r"\b(?:bake|boil|braise|broil|brown|cook|deep[\s-]?fry|fry|grill|"
    r"heat|roast|saute|sauté|sear|simmer|steam|stir[\s-]?fry|toast)\b",
    re.IGNORECASE,
)
_RECIPE_ACTIONS = re.compile(
    r"\b(?:add|bake|beat|boil|braise|broil|brown|chop|clean|cook|cover|cut|"
    r"deep[\s-]?fry|drain|fry|grill|heat|marinate|mix|peel|place|pour|"
    r"reduce|remove|rest|roast|saute|sauté|season|sear|serve|simmer|"
    r"steam|stir[\s-]?fry|stir|toast|wash|whisk)\b",
    re.IGNORECASE,
)


def _recipe_actions(text: str) -> set[str]:
    return {
        re.sub(r"[\s-]+", "-", match.group().lower())
        for match in _RECIPE_ACTIONS.finditer(text)
    }


def _main_ingredient_aliases(main_ingredient: str, instructions: str) -> set[str]:
    aliases = {main_ingredient}
    main_words = re.escape(main_ingredient).replace(r"\ ", r"\s+")
    excluded = {
        "a", "an", "and", "at", "for", "in", "into", "of", "on", "the",
        "to", "until", "with",
    }
    for match in re.finditer(rf"\b{main_words}\s+([a-z]+)\b", instructions, re.I):
        candidate = match.group(1).lower()
        if candidate not in excluded:
            aliases.add(candidate)
    return aliases


def _has_main_cooking_step(
    records: Sequence[dict],
    main_ingredient: str,
    instructions: str,
    lookup: dict | None,
) -> bool:
    aliases = _main_ingredient_aliases(main_ingredient, instructions)
    for record in records:
        text = record["text"]
        if not _COOKING_TECHNIQUES.search(text):
            continue
        mentions = set(_canonical_in_sentence(text, lookup))
        if main_ingredient in mentions or re.search(
            r"\b(?:" + "|".join(re.escape(alias) for alias in aliases) + r")\b",
            text,
            re.IGNORECASE,
        ):
            return True
    return False


def trim_reference_sentence(
    sentence: str,
    available: Iterable[str],
    lookup: dict,
    parents: dict[str, str] | None = None,
    unknown_ingredients: Iterable[str] = (),
) -> str | None:
    """Remove unavailable ingredient phrases and dependent action clauses."""
    spans = _ingredient_spans(sentence, lookup)
    unknown_spans = []
    for unknown in unknown_ingredients:
        phrase = str(unknown).replace("_", " ").strip()
        if not phrase:
            continue
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        unknown_spans.extend(
            (match.start(), match.end(), phrase)
            for match in pattern.finditer(sentence)
        )
    spans = list(dict.fromkeys(spans))
    spans = [
        span
        for span in spans
        if not any(
            span[0] < unknown_span[1] and span[1] > unknown_span[0]
            for unknown_span in unknown_spans
        )
    ]
    spans.extend(unknown_spans)
    spans = list(dict.fromkeys(spans))
    spans.sort(key=lambda span: span[0])
    available_set = {
        str(item).strip().lower().replace("_", " ") for item in available
    }
    parent_map = _normalized_parents(parents)

    def is_available(canonical: str) -> bool:
        canonical = canonical.replace("_", " ")
        return canonical in available_set or parent_map.get(canonical) in available_set

    unavailable = [span for span in spans if not is_available(span[2])]
    if not unavailable:
        return _normalize_source_spacing(sentence.strip())
    if spans and all(not is_available(canonical) for _, _, canonical in spans):
        return None

    trimmed = sentence
    for start, end, _ in reversed(unavailable):
        before = trimmed[:start]
        modifier = re.search(
            r"\b(?:(?:finely|roughly|minced|chopped|sliced|diced|cut|cleaned|"
            r"peeled|crushed|grated|cubed|ground|powdered|freshly|cooked|boiled|"
            r"fried|baked|roasted|grilled|steamed|sauteed|sautéed|marinated)\s+)+$",
            before,
            re.IGNORECASE,
        )
        if modifier:
            start = modifier.start()
            before = trimmed[:start]
        measure = re.search(
            r"\b(?:\d+\s+)?\d+(?:/\d+)?(?:\.\d+)?\s*"
            r"(?:cups?|c\.?|tablespoons?|tbsp\.?|teaspoons?|tsp\.?|"
            r"ounces?|oz\.?|pounds?|lbs?\.?|grams?|g\.?|kilograms?|kg\.?|"
            r"millilit(?:er|re)s?|ml\.?|lit(?:er|re)s?|pinch(?:es)?|"
            r"cloves?|bunch(?:es)?|stalks?|pieces?|cans?)\s+$",
            before,
            re.IGNORECASE,
        )
        if measure:
            start = measure.start()
            before = trimmed[:start]
        after = trimmed[end:]
        after = re.sub(
            r"^\s+(?:powder|paste|juice|extract|flakes?)\b",
            "",
            after,
            count=1,
            flags=re.IGNORECASE,
        )
        if (
            re.search(
                r"\b(?:add|bake|boil|braise|broil|brown|cook|fry|grill|heat|"
                r"roast|saute|sauté|sear|simmer|steam|toast)\s+(?:the\s+)?$",
                before,
                re.IGNORECASE,
            )
            and not _COOKING_VERBS.search(after)
        ):
            return None
        connectors = list(
            re.finditer(r",|\b(?:and|or|but|then)\b", before, re.IGNORECASE)
        )
        if connectors:
            connector = connectors[-1]
            action_clause = before[connector.end() : start]
            if _COOKING_VERBS.search(action_clause):
                ending = re.search(r"[.!?][\"')\]]*\s*$", trimmed)
                punctuation = ending.group(0).strip() if ending else ""
                trimmed = before[: connector.start()].rstrip(" ,;") + punctuation
                continue
            if connector.group().strip().lower() in {"and", "or", "but", "then"}:
                trimmed = before[: connector.start()].rstrip() + after
                continue
        before = before.rstrip("-")
        after = re.sub(r"^\s*-", " ", after, count=1)
        trimmed = before + after

    trimmed = re.sub(r",\s*,+", ",", trimmed)
    trimmed = re.sub(r",\s*and\b", " and", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(r"\band\s*,\s*(?=[.!?]|$)", "", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(r"\bwith\s+and\b", "with", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(r"\b(and|,)\s+(?=[.!?]|$)", "", trimmed, flags=re.IGNORECASE)
    trimmed = re.sub(
        r",\s*(?=(?:in|on|at|to|for|with|until|while)\b)",
        " ",
        trimmed,
        flags=re.IGNORECASE,
    )
    trimmed = re.sub(
        r",?\s*(?:and|or|at)?\s*(?:if|when)\s+(?:using|desired|available)\b[^.)]*",
        "",
        trimmed,
        flags=re.IGNORECASE,
    )
    trimmed = re.sub(
        r"\b(add|mix|combine|season|stir|serve)\s+and\s+",
        r"\1 ",
        trimmed,
        flags=re.IGNORECASE,
    )
    trimmed = re.sub(r"\badd\s+in\s+and\s+", "", trimmed, flags=re.IGNORECASE)
    if trimmed != sentence.strip():
        trimmed = re.sub(r"\([^()]*\)", "", trimmed)
        trimmed = re.sub(r"[()]", "", trimmed)
    trimmed = _normalize_source_spacing(trimmed)
    trimmed = re.sub(r",\s*,+", ",", trimmed)
    trimmed = re.sub(
        r",+\s*(?=(?:in|on|at|to|for|with|until|while)\b)",
        " ",
        trimmed,
        flags=re.IGNORECASE,
    )
    trimmed = re.sub(
        r"\b(combine|add|mix|stir)\s*,+\s*",
        r"\1 ",
        trimmed,
        flags=re.IGNORECASE,
    )
    trimmed = re.sub(r",\s*(?=[.!?]|$)", "", trimmed)
    trimmed = re.sub(r"\s+([,.!?])", r"\1", trimmed)
    trimmed = re.sub(r"\s{2,}", " ", trimmed).strip()
    if trimmed and trimmed[0].islower():
        trimmed = trimmed[0].upper() + trimmed[1:]
    if re.search(
        r"\b(?:add|mix|combine|coat|cook|fry|boil|simmer|serve|season)\s+"
        r"(?:in|with|and|to)\s*[,.!?]?$",
        trimmed,
        re.IGNORECASE,
    ) or re.match(
        r"^(?:when|while|if|once|after|before)\s+"
        r"(?:has|have|is|are|was|were|be)\b",
        trimmed,
        re.IGNORECASE,
    ) or re.search(
        r"\b(?:with|and|or|to|of|for)\s*[,.!?]?$",
        trimmed,
        re.IGNORECASE,
    ) or re.search(
        r"\b(?:the|a|an)\s*[,!.?]",
        trimmed,
        re.IGNORECASE,
    ) or re.search(
        r"\bpieces?\s+(?:weep|has|have)\b|\bevaporated\s+has\s+become\b",
        trimmed,
        re.IGNORECASE,
    ):
        return None
    return trimmed or None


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
    source_recipe_id: object,
    unknown_ingredients: Iterable[str] = (),
    unavailable_referents: Iterable[str] = (),
) -> tuple[list[dict], list[str]]:
    """Keep source-backed sentences in recipe order with their provenance."""
    original = split_reference_sentences(instructions)
    unavailable_terms = tuple(unknown_ingredients) + tuple(unavailable_referents)
    allowed = set(usable) | staples
    selected: list[dict] = []
    covered: set[str] = set()
    allowed_ingredient = lambda item: (
        item in allowed or parents.get(item) in allowed
    )
    for sentence_index, sentence in enumerate(original):
        step = trim_reference_sentence(
            sentence,
            allowed,
            lookup or {},
            parents,
            unavailable_terms,
        )
        if not step:
            continue
        mentions = set(_canonical_in_sentence(step, lookup))
        recognized_allowed = {
            item if item in allowed else parents[item]
            for item in mentions
            if allowed_ingredient(item)
        }
        selected.append({
            "text": step,
            "source_recipe_id": source_recipe_id,
            "source_sentence_index": sentence_index,
            "source_text": sentence,
        })
        covered.update(recognized_allowed)

    non_staples = set(usable) - staples
    unsupported = sorted((non_staples - covered) | set(unknown_ingredients))
    return selected, unsupported


def cookability_tier(
    row: object,
    pantry: Sequence[str],
    *,
    staples: Iterable[str] = (),
    allergens: Iterable[str] = (),
    parents: dict | None = None,
    lookup: dict | None = None,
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
    if _unknown_raw_ingredients(row, lookup):
        return 3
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
    lookup: dict | None = None,
    user_ingredients: Sequence[str] | None = None,
) -> list[dict]:
    """Order retrieved candidates by cookability and optional source grounding."""
    ranked: list[dict] = []
    for original_index, candidate in enumerate(candidates):
        row = candidate
        score = None
        if isinstance(candidate, tuple) and len(candidate) == 2:
            row, score = candidate
        tier = cookability_tier(
            row, pantry, staples=staples, allergens=allergens, parents=parents,
            lookup=lookup,
        )
        adapted_card = None
        grounding_coverage = 0
        surviving_sentences = 0
        dropped_core_count = 0
        if user_ingredients is not None:
            adapted_card = build_adapted_card(
                row,
                pantry,
                lookup=lookup,
                staples=staples,
                allergens=allergens,
                parents=parents,
                strict=strict,
                user_ingredients=user_ingredients,
            )
            tier = adapted_card["cookability_tier"]
            grounding_coverage = len(user_ingredients) - len(
                adapted_card["not_used_ingredients"]
            )
            surviving_sentences = len(adapted_card["steps"])
            dropped_core_count = len(adapted_card["dropped_core_ingredients"])
        if strict and tier == 3:
            continue
        pantry_set = {str(x).lower().replace("_", " ") for x in pantry} | set(staples)
        parent_map = _normalized_parents(parents)
        missing_count = sum(
            1 for item in _row_tokens(row)
            if item not in pantry_set and parent_map.get(item) not in pantry_set
        )
        unknown_raw = _unknown_raw_ingredients(row, lookup)
        missing_count += len(unknown_raw)
        ranked.append({
            "row": row,
            "score": score,
            "cookability_tier": tier,
            "ingredient_count": len(_row_tokens(row)),
            "missing_count": max(0, missing_count),
            "unknown_raw_ingredients": unknown_raw,
            "grounding_coverage": grounding_coverage,
            "surviving_sentences": surviving_sentences,
            "dropped_core_count": dropped_core_count,
            "adapted_card": adapted_card,
            "original_index": original_index,
        })
    if user_ingredients is None:
        ranked.sort(
            key=lambda item: (
                item["cookability_tier"],
                item["missing_count"],
                item["ingredient_count"],
                item["original_index"],
            )
        )
    else:
        ranked.sort(
            key=lambda item: (
                -item["grounding_coverage"],
                -item["surviving_sentences"],
                item["dropped_core_count"],
                item["cookability_tier"],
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
            adapted_card = None
            grounding_coverage = 0
            surviving_sentences = 0
            dropped_core_count = 0
            if user_ingredients is not None:
                adapted_card = build_adapted_card(
                    row,
                    pantry,
                    lookup=lookup,
                    staples=staples,
                    allergens=allergens,
                    parents=parents,
                    strict=strict,
                    user_ingredients=user_ingredients,
                )
                grounding_coverage = len(user_ingredients) - len(
                    adapted_card["not_used_ingredients"]
                )
                surviving_sentences = len(adapted_card["steps"])
                dropped_core_count = len(adapted_card["dropped_core_ingredients"])
            ranked.append({
                "row": row,
                "score": score,
                "cookability_tier": 3,
                "ingredient_count": len(_row_tokens(row)),
                "missing_count": len(_row_tokens(row)),
                "unknown_raw_ingredients": _unknown_raw_ingredients(row, lookup),
                "grounding_coverage": grounding_coverage,
                "surviving_sentences": surviving_sentences,
                "dropped_core_count": dropped_core_count,
                "adapted_card": adapted_card,
                "original_index": original_index,
            })
        if user_ingredients is None:
            ranked.sort(
                key=lambda item: (
                    item["ingredient_count"], item["missing_count"], item["original_index"]
                )
            )
        else:
            ranked.sort(
                key=lambda item: (
                    -item["grounding_coverage"],
                    -item["surviving_sentences"],
                    item["dropped_core_count"],
                    item["original_index"],
                )
            )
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
    user_ingredients: Sequence[str] | None = None,
) -> dict:
    """Build the code-derived answer card; no LLM wording is involved."""
    pantry_set = {str(item).strip().lower().replace("_", " ") for item in pantry}
    staple_set = {str(item).strip().lower().replace("_", " ") for item in staples}
    allergen_set = {str(item).strip().lower().replace("_", " ") for item in allergens}

    original_name = str(row.get("recipe_name", "")) if isinstance(row, _pd.Series) else ""
    row_tokens = _row_tokens(row)
    parent_map = _normalized_parents(parents)
    owned = pantry_set | staple_set
    unknown_raw_ingredients = _unknown_raw_ingredients(row, lookup)
    row_usable = sorted({
        item if item in owned else parent_map[item]
        for item in row_tokens
        if (item in owned or parent_map.get(item) in owned)
        and item not in allergen_set
        and parent_map.get(item) not in allergen_set
    })
    instruction_usable = {
        item if item in owned else parent_map[item]
        for item in _canonical_in_sentence(
            str(row.get("instructions", "")), lookup
        )
        if (item in owned or parent_map.get(item) in owned)
        and item not in allergen_set
        and parent_map.get(item) not in allergen_set
    }
    row_usable = sorted(set(row_usable) | instruction_usable)
    missing = sorted({
        item for item in row_tokens
        if item not in owned and parent_map.get(item) not in owned
        and item not in allergen_set
    } | set(unknown_raw_ingredients))
    dropped = list(missing)
    allowed_variants = sorted({
        item for item in row_tokens
        if item not in owned and parent_map.get(item) in owned
        and item not in allergen_set
    })
    dropped_core = [
        item for item in dropped
        if item in unknown_raw_ingredients or ingredient_importance(item) >= 3.0
    ]

    pantry_substitutes = []
    for missing_item in dropped:
        replacement = SUBSTITUTIONS.get(missing_item)
        if replacement and replacement in pantry_set:
            pantry_substitutes.append({
                "missing": missing_item,
                "replacement": replacement,
            })

    missing_named_ingredient = any(
        re.search(r"\b" + re.escape(item) + r"\b", original_name.lower())
        for item in dropped
    )
    if dropped_core or missing_named_ingredient:
        adapted_name = f"Adapted {original_name}"
    elif dropped:
        adapted_name = f"{original_name} (simplified)"
    else:
        adapted_name = original_name

    instructions = str(row.get("instructions", "") if isinstance(row, _pd.Series) else "")
    source_recipe_id = row.get("recipe_id") if isinstance(row, _pd.Series) else None
    if source_recipe_id is not None and _pd.isna(source_recipe_id):
        source_recipe_id = None
    source_sentences = split_reference_sentences(instructions)
    affected_steps = []
    for number, step in enumerate(source_sentences[:8], start=1):
        step_tokens = set(_canonical(step, lookup)) if lookup is not None else set()
        if row_tokens & step_tokens & set(dropped):
            affected_steps.append(number)

    tier = cookability_tier(
        row,
        pantry,
        staples=staple_set,
        allergens=allergen_set,
        parents=parents,
        lookup=lookup,
    )
    adapted_steps, unsupported_steps = _adapted_steps(
        instructions,
        row_usable,
        staple_set,
        lookup,
        parent_map,
        source_recipe_id,
        unknown_raw_ingredients,
        (
            ["meat"]
            if (
                len({
                    parent_map.get(item, item)
                    for item in row_tokens
                    if parent_map.get(item, item) in {
                        "beef", "chicken", "lamb", "pork", "turkey", "fish"
                    }
                    and parent_map.get(item, item) not in row_usable
                }) == 1
                and not (set(row_usable) & {
                    "beef", "chicken", "lamb", "pork", "turkey", "fish"
                })
            )
            else []
        ),
    )
    main_ingredient = next(
        (item for item in row_usable if item not in staple_set and item not in CONDIMENTS),
        "",
    )
    has_main_cooking_step = bool(source_recipe_id is not None and main_ingredient) and (
        _has_main_cooking_step(
            adapted_steps, main_ingredient, instructions, lookup
        )
    )
    if not has_main_cooking_step:
        adapted_steps = []
        if main_ingredient and main_ingredient not in unsupported_steps:
            unsupported_steps.append(main_ingredient)
    if unsupported_steps or not has_main_cooking_step:
        tier = 3

    if (
        "pork" in row_usable
        and "soy sauce" in row_usable
        and any("adobo" in item for item in original_name.lower().split())
        and dropped
    ):
        adapted_name = "Soy-braised pork"

    if not has_main_cooking_step:
        adaptation_note = (
            "Heavily adapted: the dataset has no source-backed cooking sentence for this ingredient "
            f"combination. Closest reference dish: {original_name or 'unknown recipe'}. "
            "No cooking steps are inferred."
        )
    elif unsupported_steps:
        adaptation_note = (
            "Heavily adapted: source steps do not cover "
            + _natural_list(unsupported_steps)
            + "; no steps are invented."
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
                f"This version skips {dropped_text} but keeps soy sauce, "
                "so it's a soy-braised pork "
                f"rather than a classic {original_name}."
            )
        else:
            adaptation_note = (
                f"This version skips {dropped_text} from the reference recipe; "
                f"it's now {adapted_name}."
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
    used_ingredients = set()
    for step in adapted_steps:
        for item in _canonical_in_sentence(step["text"], lookup):
            if item in owned and item not in allergen_set:
                used_ingredients.add(item)
            elif parent_map.get(item) in owned and parent_map.get(item) not in allergen_set:
                used_ingredients.add(parent_map[item])
    requested_ingredients = list(dict.fromkeys(
        str(item).strip().lower().replace("_", " ")
        for item in (user_ingredients if user_ingredients is not None else pantry)
        if str(item).strip()
    ))
    not_used_ingredients = [
        item for item in requested_ingredients if item not in used_ingredients
    ]

    return {
        "adapted_name": adapted_name,
        "usable_ingredients": sorted(used_ingredients),
        "not_used_ingredients": not_used_ingredients,
        "allowed_ingredient_variants": allowed_variants,
        "ingredient_parents": parent_map,
        "steps": adapted_steps,
        "unsupported_steps": unsupported_steps,
        "source_recipe_id": source_recipe_id,
        "has_main_cooking_step": has_main_cooking_step,
        "dropped_ingredients": dropped,
        "dropped_core_ingredients": dropped_core,
        "unknown_core_ingredients": unknown_raw_ingredients,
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

    source_steps = list(card.get("steps", ()))
    missing_sources = [
        number
        for number, step in enumerate(source_steps, start=1)
        if not isinstance(step, dict)
        or step.get("source_recipe_id") is None
        or not isinstance(step.get("source_sentence_index"), int)
        or step.get("source_sentence_index") < 0
        or not step.get("text")
    ]
    if missing_sources:
        return False, [
            f"step {number} has no source provenance" for number in missing_sources
        ]
    output_steps = re.findall(r"(?m)^\s*\d+[.)]\s*(.+?)\s*$", str(text))
    action_violations = []
    for number, output_step in enumerate(output_steps, start=1):
        if number > len(source_steps):
            return False, [f"step {number} has no source provenance"]
        added_actions = _recipe_actions(output_step) - _recipe_actions(
            source_steps[number - 1]["text"]
        )
        if added_actions:
            action_violations.append(
                f"step {number} adds unsupported cooking action: "
                + ", ".join(sorted(added_actions))
            )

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
    violations.extend(action_violations)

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
    uncovered = sorted(usable_non_staples - set(step_mentions))
    violations.extend(f"uncovered ingredient: {item}" for item in uncovered)
    return not violations, sorted(set(violations))
