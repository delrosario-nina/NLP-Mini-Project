"""Data loading, retrieval scoring, and recipe cards for the web interface.

Split from the original rag.py so each file has one job:
    retrieval.py   parquet -> assets -> hybrid hits -> JSON cards   (this file)
    prompts.py     hits -> LLM prompt -> streamed answer

The shared alias map and constraint definitions live in ``src/``. This module
adapts them to the webapp and owns webapp retrieval, including fuzzy typo
resolution and in-memory diet/time masks from notebooks/03_retrieval.ipynb.

HOW TO USE
    From the repository root:
        uvicorn app:app --app-dir webapp --reload --port 8000

It only reads local artifacts and never writes to tracked files:
    data/processed/cleaned_recipes.parquet   (notebooks 01 + 02)
    data/processed/alias_map.json            (notebook 02)
    data/processed/recipe_vecs_*.npy         (notebook 04; rebuilt if absent)
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi
from rapidfuzz.distance import DamerauLevenshtein

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from alias_map import parents_map  # noqa: E402
from dish_groups import (  # noqa: E402
    build_groups,
    ingredient_importance,
    normalize_name,
    version_facts as _version_facts,
)
from ingredient_utils import (  # noqa: E402
    build_lookup,
    load_alias_map,
    parse_query as _parse_ingredient_query,
)
from pantry_adapt import split_reference_sentences  # noqa: E402

# Same constants as notebook 04.
EMBED_MODEL = "intfloat/multilingual-e5-small"
TOP_K = 3
RRF_K = 60
HYBRID_PARTS = ["bm25", "dense"]
METHODS = ("overlap", "bm25", "dense", "hybrid")
MAX_STEPS = 8
FUZZY_ENABLED = True
STAPLES = {"salt", "cooking oil", "water", "black pepper", "sugar"}
STOPWORDS = set("""
i me my we our us you your he she they it have has had am is are was were be been being
only just really please suggest recommend recipe recipes cook make cooking meal dish what
can could would should tell show give need want find looking there here some any all with
recip resipe luto
or to of the a an in on by from about as into for today tonight may meron mayroon
akong ako ko mo niya nila tayo ba na ang ng mga ay para lang po sana pa vegetarian vegan
pescatarian veggies meat meatless no without walang karne plant based diet minute minutes
min mins hour hours hr hrs oras minuto minutos half kalahating maximum max within time
one two three four five six seven eight nine ten eleven twelve fifteen twenty thirty
isang dalawang tatlong apat lima anim pito walo siyam sampu bigyan konti konting
""".split())
_STOPWORD_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(word) for word in sorted(STOPWORDS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)

_ANIMAL_PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern in [
    r"\b(?:meat|pork|bacon|ham|sausage|beef|veal|lamb|mutton|goat|chicken|turkey|duck|quail|venison)\b",
    r"\b(?:fish|seafood|shrimp|prawn|crab|lobster|squid|octopus|clam|mussel|anchovy|sardines?|tuna|salmon|cod|tilapia|mackerel|herring|oyster(?!\s+mushroom))\b",
    r"\b(?:dilis|tuyo|tinapa|daing|galunggong|bangus|sardinas|isdang|balyena)\b",
    r"\b(?:manok|baboy|baka|karne|laman|isda|hipon|alimango|alimasag|pusit|pato|itik|kambing|tupa|kalabaw|usa)\b",
    r"\b(?:patis|bagoong(?:\s+(?:alamang|isda))?|alamang|fish\s+sauce|oyster\s+sauce|shrimp\s+paste|lard|mantika\s+ng\s+baboy|gelatin|gelatine)\b",
    r"\b(?:chicken|beef|fish|pork|bone)\s+(?:stock|broth)\b",
    r"\b(?:worcestershire\s+sauce|isinglass|broth|stock|bouillon)\b",
]]
_VEGAN_PATTERNS = [re.compile(pattern, re.IGNORECASE) for pattern in [
    r"\b(?:egg|eggs|itlog|honey|pulot)\b",
    r"\b(?:milk|cream|butter|cheese|yogurt|yoghurt|ghee|whey|casein|mayonnaise|margarine|shortening|condensed\s+milk|evaporated\s+milk|dairy)\b",
]]


def _strip_query_stopwords(text: str) -> str:
    cleaned = str(text).lower().replace("-", " ")
    cleaned = _STOPWORD_RE.sub(" ", cleaned)
    return re.sub(r"\b\d+\b", " ", cleaned)


def _fuzzy_lookup(token: str, lookup: dict) -> tuple[str, str] | None:
    if not FUZZY_ENABLED or len(token) <= 3:
        return None
    max_edits = 1 if len(token) <= 8 else 2
    candidates = []
    for key, canonical in lookup.items():
        if " " in key or key.startswith("=") or len(key) <= 3:
            continue
        distance = DamerauLevenshtein.distance(token, key)
        if distance <= max_edits:
            candidates.append((distance, key, canonical))
    if not candidates:
        return None
    best_distance = min(item[0] for item in candidates)
    best = [item for item in candidates if item[0] == best_distance]
    if len({item[2] for item in best}) != 1:
        return None
    _, key, canonical = sorted(best, key=lambda item: item[1])[0]
    return key, canonical


def resolve_query(query: str, lookup: dict) -> tuple[list[str], dict[str, str], list[str]]:
    """Resolve aliases and cautious fuzzy typo corrections for one pantry query."""
    canonicals, leftover = _parse_ingredient_query(
        _strip_query_stopwords(query), lookup
    )
    corrections: dict[str, str] = {}
    unmapped = []
    for token in leftover:
        if token in STOPWORDS or token.isdigit():
            continue
        match = _fuzzy_lookup(token, lookup)
        if match:
            key, canonical = match
            if canonical not in canonicals:
                canonicals.append(canonical)
            corrections[token] = key
        else:
            unmapped.append(token)
    return canonicals, corrections, unmapped


def parse_query(query: str, lookup: dict) -> tuple[list[str], list[str]]:
    """Keep the shared parser signature while adding webapp typo handling."""
    canonicals, _, unmapped = resolve_query(query, lookup)
    return canonicals, unmapped


def _recipe_diet_tags(recipe: pd.Series) -> tuple[bool, bool]:
    values = [recipe.get("recipe_name", "")]
    for column in ("ingredient_lines", "ingredient_list", "canonical_ingredients"):
        value = recipe.get(column, None)
        if isinstance(value, (list, tuple, set, np.ndarray)):
            values.extend(value)
        elif value is not None and not pd.isna(value):
            values.append(value)
    text = " ".join(map(str, values)).lower().replace("_", " ")
    text = re.sub(
        r"\b(?:vegetable|mushroom)\s+(?:stock|broth|bouillon)\b"
        r"|\bcoconut\s+(?:milk|cream)\b|\bpeanut butter\b",
        " ", text,
    )
    vegetarian = not any(pattern.search(text) for pattern in _ANIMAL_PATTERNS)
    vegan = vegetarian and not any(pattern.search(text) for pattern in _VEGAN_PATTERNS)
    return vegetarian, vegan


def build_mask(
    df: pd.DataFrame,
    diet: str | None = None,
    max_minutes: int | None = None,
    keep_unknown_time: bool = False,
) -> pd.Series:
    """Build an in-memory diet/time candidate mask before retrieval ranking."""
    if diet not in (None, "vegetarian", "vegan", "pescatarian"):
        raise ValueError("Unsupported diet constraint.")
    mask = pd.Series(True, index=df.index, dtype=bool)
    if diet in ("vegetarian", "vegan"):
        mask &= df[f"is_{diet}"].fillna(False).astype(bool)
    elif diet == "pescatarian":
        banned = DIET_EXCLUSIONS[diet]
        mask &= ~df["canon_match"].map(lambda ingredients: bool(banned & ingredients))
    if max_minutes is not None:
        if "total_time_min" not in df.columns:
            raise ValueError("total_time_min is required for time filtering.")
        times = pd.to_numeric(df["total_time_min"], errors="coerce")
        mask &= times.le(max_minutes) | (bool(keep_unknown_time) & times.isna())
    return mask


def mask_positions(mask: pd.Series) -> list[int]:
    """Return row positions allowed by a mask, preserving dataframe order."""
    return np.flatnonzero(mask.to_numpy(dtype=bool)).tolist()


class AssetsMissing(RuntimeError):
    """Raised when the notebook artifacts the app depends on are absent."""


@dataclass
class Assets:
    """Everything loaded once at startup, shared by every request."""

    df: pd.DataFrame
    lookup: dict
    parents: dict
    groups: dict
    bm25: object
    embedder: object
    vecs: np.ndarray


def load_assets(progress=print) -> Assets:
    """Load recipes, alias map, BM25 index and embeddings.

    The embedding cache is rebuilt (and saved) only when it is missing or does
    not match the current recipe count, exactly like notebook 04.
    """
    parquet = ROOT / "data/processed/cleaned_recipes.parquet"
    alias_path = ROOT / "data/processed/alias_map.json"
    missing = [p for p in (parquet, alias_path) if not p.exists()]
    if missing:
        names = ", ".join(str(p.relative_to(ROOT)) for p in missing)
        raise AssetsMissing(
            "Recipe artifacts are missing: "
            f"{names}. Run notebooks 01 and 02 first, then restart the app."
        )

    df = pd.read_parquet(parquet)
    required = {"recipe_name", "ingredients", "instructions", "canonical_ingredients"}
    absent = required - set(df.columns)
    if absent:
        raise AssetsMissing(
            "The recipe parquet is missing columns "
            f"{sorted(absent)}. Re-run notebooks 01 and 02."
        )

    alias_map = load_alias_map(alias_path)
    lookup, _ = build_lookup(alias_map)
    parents = parents_map()
    diet_tags = df.apply(_recipe_diet_tags, axis=1)
    df["is_vegetarian"] = diet_tags.map(lambda tags: tags[0])
    df["is_vegan"] = diet_tags.map(lambda tags: tags[1])
    df["canon_list"] = df["canonical_ingredients"].map(list)
    df["canon_set"] = df["canon_list"].map(set)
    # Matching set: a recipe's canonicals plus their generic parents, so a
    # pantry "pork" matches a recipe that uses pork belly, and "fish" matches
    # a bangus dish. Exact-cut recipes still outrank generic ones because they
    # contain BOTH tokens.
    df["canon_match"] = df["canon_list"].map(
        lambda lst: set(lst) | {parents[c] for c in lst if c in parents}
    )

    bm25 = BM25Okapi([[x.replace(" ", "_") for x in sorted(s)] for s in df["canon_match"]])
    groups = {group.name_key: group for group in build_groups(df)}

    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(EMBED_MODEL)
    cache = ROOT / "data/processed" / f"recipe_vecs_{EMBED_MODEL.split('/')[-1]}.npy"
    vecs = np.load(cache) if cache.exists() else None
    if vecs is None or vecs.shape[0] != len(df):
        vecs = _embed_passages(df, embedder, cache, progress=progress)

    progress(f"Loaded {len(df)} recipes | {len(alias_map)} canonical ingredients")
    return Assets(
        df=df, lookup=lookup, parents=parents, groups=groups, bm25=bm25,
        embedder=embedder, vecs=vecs,
    )


def _embed_passages(df: pd.DataFrame, embedder, cache: Path, progress=print) -> np.ndarray:
    """Build the passage embeddings and cache them, mirroring notebook 04."""
    doc_text = (
        df["recipe_name"].astype(str)
        + ". Ingredients: "
        + df["canon_list"].map(lambda items: ", ".join(items))
    ).tolist()
    passages = ["passage: " + text for text in doc_text]
    chunks = []
    for start in range(0, len(passages), 200):
        chunks.append(
            embedder.encode(
                passages[start : start + 200],
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )
        progress(f"Embedded {min(start + 200, len(passages))}/{len(passages)} recipes")
    vecs = np.vstack(chunks)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, vecs)
    return vecs


def retrieval_query(pantry: str, followup: str, lookup: dict) -> str:
    """Keep the pantry, but extend it when a follow-up names new ingredients."""
    base, _ = parse_query(pantry, lookup)
    extra, _ = parse_query(followup, lookup)
    if set(extra) - set(base):
        return f"{pantry}, {followup}"
    return pantry


# --- shared query-constraint definitions -------------------------------------
# Constraint parsing, dish categories, and pantry expansion remain shared with
# src; fuzzy pantry resolution and retrieval ranking are webapp-local.

from query_understanding import (  # noqa: E402
    category_positions,
    DIET_EXCLUSIONS,
    is_novelty,
    merge_constraints as _merge_constraints,
)
from query_understanding import apply_constraints as _apply_query_constraints  # noqa: E402
from query_understanding import expand_pantry as _expand_canonicals  # noqa: E402
from query_understanding import parse_constraints as _parse_constraints  # noqa: E402


def _normalize_constraint_text(text: str) -> str:
    return re.sub(r"\bwalang\s+karne\b", "vegetarian", str(text), flags=re.IGNORECASE)


def parse_constraints(text: str, lookup: dict | None = None) -> dict:
    """Parse webapp constraints while interpreting ``walang karne`` as vegetarian."""
    return _parse_constraints(_normalize_constraint_text(text), lookup)


def merge_constraints(lookup: dict, texts: Sequence[str]) -> dict:
    """Use shared constraint parsing, correcting the Tagalog meat-only phrase."""
    normalized = [_normalize_constraint_text(text) for text in texts]
    return _merge_constraints(lookup, normalized)


def accumulate_pantry(lookup: dict, texts: Sequence[str]) -> tuple[list[str], list[str]]:
    """Accumulate exact and fuzzy-resolved ingredient mentions across turns."""
    canonicals: list[str] = []
    unmapped: list[str] = []
    for text in texts:
        found, _, leftover = resolve_query(text, lookup)
        for canonical in found:
            if canonical not in canonicals:
                canonicals.append(canonical)
        if found:
            for token in leftover:
                if token not in unmapped:
                    unmapped.append(token)
    return canonicals, unmapped


def pantry_changed(lookup: dict, prior_texts: Sequence[str], texts: Sequence[str]) -> bool:
    prior, _ = accumulate_pantry(lookup, prior_texts)
    current, _ = accumulate_pantry(lookup, texts)
    if set(current) - set(prior):
        return True
    old = merge_constraints(lookup, prior_texts)
    new = merge_constraints(lookup, texts)
    return (
        old["diet"] != new["diet"]
        or old["max_minutes"] != new["max_minutes"]
        or old["category"] != new["category"]
        or old["allergens"] != new["allergens"]
    )


def expand_pantry(assets: Assets, canon: Sequence[str]) -> list[str]:
    """Pantry canonicals plus their generic parents (kasim -> pork shoulder, pork)."""
    return _expand_canonicals(assets.parents, canon)


def apply_constraints(assets: Assets, hits, pantry, constraints):
    """Filter retrieved recipes by the resolved constraints (see src module)."""
    filtered, report = _apply_query_constraints(assets.df, hits, pantry, constraints)
    if not filtered:
        for key in (
            "diet_fallback",
            "time_fallback",
            "category_fallback",
            "allergen_fallback",
        ):
            report[key] = False
    return filtered, report


def rank_by_pantry_fit(assets: Assets, hits, pantry: Sequence[str]):
    """Prefer recipes using pantry ingredients beyond staples, then minimize gaps."""
    def key(hit):
        pos, score = hit
        facts = recipe_facts(assets.df.iloc[pos], pantry)
        meaningful_matches = [
            item for item in facts["matched"] if str(item).strip().lower() not in STAPLES
        ]
        matched_weight = sum(ingredient_importance(item) for item in meaningful_matches)
        return (
            -len(meaningful_matches),
            len(facts["missing"]),
            -len(facts["matched"]),
            -matched_weight,
            is_novelty(assets.df.iloc[pos]["recipe_name"]),
            facts["missing_cost"],
            facts["budget_minutes"],
            -float(score),
        )

    return sorted(hits, key=key)


# --- retrieval scoring (port of notebook 04) ---------------------------------


def overlap_scores(assets: Assets, query_canon: Sequence[str]) -> np.ndarray:
    """Matched-count score with ingredient coverage as a tie-breaker.

    Uses ``canon_match`` (canonicals + their generic parents) so a generic
    pantry item also hits specific-cut recipes.
    """
    q = set(query_canon)
    out = np.zeros(len(assets.df))
    if not q:
        return out
    for i, canon in enumerate(assets.df["canon_match"]):
        matched = len(q & canon)
        out[i] = matched + 0.5 * (matched / max(1, len(canon)))
    return out


def bm25_scores(assets: Assets, query_canon: Sequence[str]) -> np.ndarray:
    tokens = [item.replace(" ", "_") for item in query_canon]
    return assets.bm25.get_scores(tokens) if tokens else np.zeros(len(assets.df))


def dense_scores(assets: Assets, query: str, query_canon: Sequence[str]) -> np.ndarray:
    text = ("Ingredients: " + ", ".join(query_canon)) if query_canon else query
    vec = assets.embedder.encode(["query: " + text], normalize_embeddings=True)[0]
    return assets.vecs @ vec


def rank_of(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)
    return ranks


def search(
    assets: Assets,
    query: str,
    method: str = "hybrid",
    k: int = TOP_K,
    restrict_positions: Sequence[int] | None = None,
) -> tuple[list[tuple[int, float]], list[str], list[str]]:
    """Return ([(row_position, score), ...], canonicals, unmapped tokens).

    ``restrict_positions`` limits candidates before scoring/ranking. It is
    used for diet, time, and dish-type filters.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown retrieval method {method!r}. Choose from {METHODS}.")

    canon, unmapped = parse_query(query, assets.lookup)
    if not canon:
        return [], canon, unmapped

    matched = np.fromiter(
        (bool(set(canon) & ingredients) for ingredients in assets.df["canon_match"]),
        dtype=bool,
        count=len(assets.df),
    )
    eligible = matched.copy()
    if restrict_positions is not None:
        allowed_mask = np.zeros(len(assets.df), dtype=bool)
        allowed = np.asarray(list(restrict_positions), dtype=int)
        allowed_mask[allowed] = True
        eligible &= allowed_mask
    if not eligible.any():
        return [], canon, unmapped

    parts = {
        "overlap": overlap_scores(assets, canon),
        "bm25": bm25_scores(assets, canon),
        "dense": dense_scores(assets, query, canon),
    }
    if method == "hybrid":
        scores = np.zeros(len(assets.df), dtype=float)
        candidates = np.zeros(len(assets.df), dtype=bool)
        for name in HYBRID_PARTS:
            method_mask = eligible & np.isfinite(parts[name])
            if name == "bm25":
                method_mask &= parts[name] > 0
            positions = np.flatnonzero(method_mask)
            order = positions[np.argsort(-parts[name][positions], kind="stable")]
            scores[order] += 1.0 / (RRF_K + np.arange(1, len(order) + 1))
            candidates |= method_mask
        eligible = candidates
    else:
        scores = parts[method]
        if method == "bm25":
            eligible &= scores > 0

    positions = np.flatnonzero(eligible & np.isfinite(scores))
    order = positions[np.argsort(-scores[positions], kind="stable")][:k]
    hits = [(int(pos), float(scores[pos])) for pos in order]
    return hits, canon, unmapped


# --- JSON-safe recipe cards --------------------------------------------------


def _number(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else round(number, 1)


def _steps(row: pd.Series, limit: int = MAX_STEPS) -> list[dict]:
    recipe_id = row.get("recipe_id")
    if recipe_id is None or pd.isna(recipe_id):
        return []
    if hasattr(recipe_id, "item"):
        recipe_id = recipe_id.item()
    sentences = split_reference_sentences(str(row.get("instructions", "")))
    return [
        {
            "text": sentence,
            "source_recipe_id": recipe_id,
            "source_sentence_index": index,
        }
        for index, sentence in enumerate(sentences[:limit])
    ]


def _ingredient_lines(row: pd.Series) -> list[str]:
    """Raw ingredient lines with quantities, e.g. '2 lbs chicken'."""
    parts = [
        re.sub(r"\s*\(note\s*\d+\)", "", part.strip(), flags=re.IGNORECASE)
        for part in str(row.get("ingredients", "")).split("|")
    ]
    return [part for part in parts if part]


def _servings_text(value) -> str:
    """Render servings without a trailing '.0' (4.0 / '4.0' -> '4')."""
    if value in (None, "", 0):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    text = str(value)
    if text.endswith(".0"):
        return text[:-2]
    return text


def recipe_facts(row: pd.Series, pantry: Sequence[str]) -> dict:
    """Recipe facts with pantry staples omitted from the missing list."""
    facts = _version_facts(row, pantry)
    missing_staples = {
        item for item in facts["missing"] if str(item).strip().lower() in STAPLES
    }
    facts["missing"] = [
        item for item in facts["missing"] if str(item).strip().lower() not in STAPLES
    ]
    facts["missing_cost"] = max(
        0.0,
        float(facts["missing_cost"])
        - sum(ingredient_importance(item) for item in missing_staples),
    )
    return facts


def summarize_hits(assets: Assets, hits, query_canon: Sequence[str]) -> list[dict]:
    """JSON-safe recipe cards for the UI, including pantry-fit details."""
    cards = []
    for rank, (pos, score) in enumerate(hits, start=1):
        row = assets.df.iloc[pos]
        source_recipe_id = row.get("recipe_id")
        if (
            source_recipe_id is not None
            and not pd.isna(source_recipe_id)
            and hasattr(source_recipe_id, "item")
        ):
            source_recipe_id = source_recipe_id.item()
        facts = recipe_facts(row, query_canon)
        cards.append(
            {
                "rank": rank,
                "row": pos,
                "source_recipe_id": source_recipe_id,
                "score": round(float(score), 6),
                "name": facts["name"],
                "time": facts["display_time"],
                "active_minutes": _number(facts["active_minutes"]),
                "servings": _servings_text(facts["servings"]),
                "matched": facts["matched"],
                "missing": facts["missing"],
                "missing_ingredients": facts["missing"],
                "missing_cost": facts["missing_cost"],
                "techniques": facts["techniques"],
                "steps": _steps(row),
                "instructions": _steps(row, limit=40),
                "ingredient_lines": _ingredient_lines(row),
                "ingredients": [str(item) for item in row["canon_list"]],
            }
        )
    return cards


def version_cards(
    assets: Assets,
    top_pos: int,
    pantry: Sequence[str],
    limit: int = 3,
    allowed_positions: Sequence[int] | None = None,
) -> list[dict]:
    """Cards for the other versions of the top dish (pork adobo has five)."""
    row = assets.df.iloc[top_pos]
    group = assets.groups.get(normalize_name(row["recipe_name"]))
    if group is None or len(group.rows) < 2:
        return []
    group_rows = list(group.rows)
    if allowed_positions is not None:
        allowed = set(allowed_positions)
        group_rows = [pos for pos in group_rows if pos in allowed]
    if len(group_rows) < 2:
        return []
    positions = sorted(
        group_rows,
        key=lambda pos: (
            len(recipe_facts(assets.df.iloc[pos], pantry)["missing"]),
            -len(recipe_facts(assets.df.iloc[pos], pantry)["matched"]),
            recipe_facts(assets.df.iloc[pos], pantry)["missing_cost"],
            recipe_facts(assets.df.iloc[pos], pantry)["budget_minutes"],
            pos,
        ),
    )[: limit + 1]
    fastest = min(
        group_rows,
        key=lambda pos: recipe_facts(assets.df.iloc[pos], pantry)["budget_minutes"],
    )
    if fastest not in positions:
        positions[-1] = fastest
    others = [pos for pos in positions if pos != top_pos][:limit]
    if not others:
        return []
    cards = summarize_hits(assets, [(pos, 0.0) for pos in others], pantry)
    for card in cards:
        card["is_version"] = True
    return cards
