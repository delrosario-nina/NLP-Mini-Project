"""Shared offline retrieval evaluation for notebooks and the web application."""

from __future__ import annotations

import random
from pathlib import Path
import sys
import time
from typing import Iterable

import pandas as pd

from retrieval_metrics import ranking_metrics


ROOT = Path(__file__).resolve().parents[1]
WEBAPP_DIR = ROOT / "webapp"
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

import retrieval as production_retrieval


DIET_VALUES = ("vegetarian", "vegan")


def _benchmark_alias(
    canonical: str,
    language: str,
    reverse_lookup: dict[str, list[str]],
    rng: random.Random,
) -> str:
    aliases = reverse_lookup.get(canonical, [])
    if language == "English" or not aliases:
        return canonical
    if language == "Tagalog":
        hints = {
            "bawang", "sibuyas", "luya", "kamatis", "sili", "sitaw",
            "patis", "toyo", "suka", "talong", "kangkong", "dahon",
            "laurel", "bagoong", "buko", "saging", "dilis", "hipon",
        }
        local = [
            alias for alias in aliases
            if any(word in alias.split() for word in hints)
        ]
        return rng.choice(local or aliases)
    return rng.choice(aliases) if rng.random() < 0.5 else canonical


def _typo_noise(term: str, rng: random.Random) -> str:
    words = term.split()
    choices = [i for i, word in enumerate(words) if len(word) >= 4]
    if not choices:
        return term
    index = rng.choice(choices)
    word = words[index]
    position = rng.randrange(1, len(word) - 1)
    operation = rng.choice(("drop", "swap", "duplicate"))
    if operation == "drop":
        words[index] = word[:position] + word[position + 1:]
    elif operation == "swap":
        words[index] = (
            word[:position]
            + word[position + 1]
            + word[position]
            + word[position + 2:]
        )
    else:
        words[index] = (
            word[:position] + word[position] + word[position:]
        )
    return " ".join(words)


def generate_synthetic_queries(
    assets,
    max_queries: int = 30,
    query_fraction_range: tuple[float, float] = (0.60, 0.80),
    typo_rate: float = 0.20,
    seed: int = 42,
    max_visible_ingredients: int | None = None,
) -> list[dict]:
    """Generate reproducible pantry queries; max_queries is total across languages."""
    if max_visible_ingredients is not None and max_visible_ingredients < 1:
        raise ValueError("max_visible_ingredients must be at least 1")

    rng = random.Random(seed)
    eligible = []
    for position, (_, row) in enumerate(assets.df.iterrows()):
        ingredients = list(dict.fromkeys(row["canonical_ingredients"]))
        if len(ingredients) >= 2:
            eligible.append((position, ingredients, row))
    rng.shuffle(eligible)
    selected = eligible[: max(1, min(max_queries, len(eligible)))]

    reverse_lookup: dict[str, list[str]] = {}
    for alias, canonical in assets.lookup.items():
        if not str(alias).startswith("=") and alias != canonical:
            reverse_lookup.setdefault(canonical, []).append(alias)
    for aliases in reverse_lookup.values():
        aliases.sort()

    languages = ("English", "Tagalog", "Taglish")
    queries = []
    for index, (position, ingredients, row) in enumerate(selected):
        language = languages[index % len(languages)]
        fraction = rng.uniform(*query_fraction_range)
        ingredient_limit = len(ingredients) - 1
        if max_visible_ingredients is not None:
            ingredient_limit = min(ingredient_limit, max_visible_ingredients)
        count = min(
            ingredient_limit,
            max(1, round(len(ingredients) * fraction)),
        )
        visible = rng.sample(ingredients, count)
        terms = [
            _benchmark_alias(item, language, reverse_lookup, rng)
            for item in visible
        ]
        if terms and rng.random() < typo_rate:
            typo_index = rng.randrange(len(terms))
            terms[typo_index] = _typo_noise(terms[typo_index], rng)

        diet = None
        if index % 3 == 0 and bool(row["is_vegan"]):
            diet = "vegan"
        elif index % 3 == 1 and bool(row["is_vegetarian"]):
            diet = "vegetarian"

        minutes = pd.to_numeric(
            pd.Series([row["total_time_min"]]), errors="coerce"
        ).iloc[0]
        limit = None if pd.isna(minutes) else int(minutes) + rng.choice((0, 15, 30))

        pantry = ", ".join(terms)
        diet_text = ""
        if diet == "vegan":
            diet_text = "plant based" if language != "Tagalog" else "walang produktong hayop"
        elif diet == "vegetarian":
            diet_text = "vegetarian" if language != "Tagalog" else "walang karne"

        time_text = ""
        if limit is not None:
            if language == "Tagalog":
                time_text = "kalahating oras" if limit == 30 else f"{limit} minuto"
            elif limit == 60:
                time_text = "1 hr"
            else:
                time_text = f"{limit} mins"

        if language == "Tagalog":
            text = f"May {pantry} ako"
        elif language == "Taglish":
            text = f"May {pantry} ako"
        else:
            text = f"I have {pantry}"
        extras = [item for item in (diet_text, time_text) if item]
        if extras:
            text += ", " + ", ".join(extras)

        queries.append({
            "language": language,
            "target_position": position,
            "target_recipe_id": row["recipe_id"],
            "target_name": row["recipe_name"],
            "query": text,
            "diet": diet,
            "max_minutes": limit,
            "visible_ingredients": visible,
        })
    return queries


def dish_relevance_ids(
    assets,
    target_position: int,
    include_versions: bool = True,
) -> set:
    """Return exact recipe ID by default or all versions of the target dish."""
    target = assets.df.iloc[target_position]
    target_id = target["recipe_id"]
    if not include_versions:
        return {target_id}
    key = production_retrieval.normalize_name(target["recipe_name"])
    positions = [
        position for position, row in assets.df.iterrows()
        if production_retrieval.normalize_name(row["recipe_name"]) == key
    ]
    return {assets.df.iloc[position]["recipe_id"] for position in positions}


def evaluate_query_preprocessing(
    assets,
    max_queries: int = 300,
    seed: int = 42,
    typo_rate: float = 0.20,
) -> pd.DataFrame:
    """Measure query normalization against generated known ingredients per language."""
    queries = generate_synthetic_queries(
        assets,
        max_queries=max_queries,
        typo_rate=typo_rate,
        seed=seed,
    )
    rows = []
    for item in queries:
        expected = set(item["visible_ingredients"])
        predicted, _ = production_retrieval.parse_query(item["query"], assets.lookup)
        predicted = set(predicted)
        correct = len(expected & predicted)
        precision = correct / len(predicted) if predicted else 0.0
        recall = correct / len(expected) if expected else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )
        rows.append({
            "language": item["language"],
            "ingredient_precision": precision,
            "ingredient_recall": recall,
            "ingredient_f1": f1,
            "exact_ingredient_match": float(expected == predicted),
        })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.groupby("language", as_index=False).agg(
        query_count=("ingredient_f1", "count"),
        ingredient_precision=("ingredient_precision", "mean"),
        ingredient_recall=("ingredient_recall", "mean"),
        ingredient_f1=("ingredient_f1", "mean"),
        exact_ingredient_match_rate=("exact_ingredient_match", "mean"),
    )


def evaluate_retrieval(
    assets,
    max_queries: int = 30,
    top_k: int = 5,
    seed: int = 42,
    methods: Iterable[str] = ("overlap", "bm25", "dense", "hybrid"),
    apply_constraints: bool = True,
) -> pd.DataFrame:
    """Evaluate production retrieval by language and method on shared queries."""
    rows = []
    queries = generate_synthetic_queries(
        assets,
        max_queries=max_queries,
        seed=seed,
    )
    for method in methods:
        if method not in production_retrieval.METHODS:
            raise ValueError(
                f"Unknown retrieval method {method!r}; "
                f"choose from {production_retrieval.METHODS}"
            )
        for item in queries:
            filter_positions = None
            if apply_constraints and (
                item["diet"] is not None or item["max_minutes"] is not None
            ):
                mask = production_retrieval.build_mask(
                    assets.df,
                    diet=item["diet"],
                    max_minutes=item["max_minutes"],
                )
                filter_positions = production_retrieval.mask_positions(mask)

            started = time.perf_counter()
            hits, _, _ = production_retrieval.search(
                assets,
                item["query"],
                method=method,
                k=top_k,
                restrict_positions=filter_positions,
            )
            latency_ms = (time.perf_counter() - started) * 1000
            ranked_ids = [
                assets.df.iloc[position]["recipe_id"]
                for position, _ in hits
            ]
            relevant_ids = dish_relevance_ids(
                assets,
                item["target_position"],
                include_versions=True,
            )
            metrics = ranking_metrics(relevant_ids, ranked_ids, k=top_k)
            rows.append({
                "language": item["language"],
                "retriever": method,
                "target_name": item["target_name"],
                "query": item["query"],
                "target_hit_at_k": float(
                    item["target_recipe_id"] in ranked_ids[:top_k]
                ),
                "latency_ms": latency_ms,
                **metrics,
            })

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return frame.groupby(
        ["language", "retriever"],
        as_index=False,
    ).agg(
        query_count=("query", "count"),
        target_hit_rate_at_k=("target_hit_at_k", "mean"),
        hit_rate_at_k=("hit_rate_at_k", "mean"),
        precision_at_k=("precision_at_k", "mean"),
        recall_at_k=("recall_at_k", "mean"),
        mrr_at_k=("mrr_at_k", "mean"),
        ndcg_at_k=("ndcg_at_k", "mean"),
        mean_latency_ms=("latency_ms", "mean"),
        median_latency_ms=("latency_ms", "median"),
    )
