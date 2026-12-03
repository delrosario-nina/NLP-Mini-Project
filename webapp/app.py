"""FastAPI entry point for the Pinoy Recipe RAG web interface.

HOW TO USE
    From the repository root:
        uvicorn app:app --app-dir webapp --reload --port 8000
    or:
        python webapp/app.py

    Then open http://localhost:8000

Endpoints
    GET  /            the single-page interface
    GET  /api/health  assets loaded? Ollama reachable? model pulled?
    POST /api/search  retrieval only (no LLM, always works offline)
    POST /api/chat    streamed answer via Server-Sent Events

The app is read-only with respect to the repository: it reads the artifacts in
data/processed/ and requires Ollama for chat responses.
"""

from __future__ import annotations

import json
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import prompts  # noqa: E402
import retrieval  # noqa: E402
from pantry_adapt import (  # noqa: E402

    get_staples,
    rank_cookability,
    validate_adapted_output,
)
from query_understanding import classify_match, detect_strict_pantry  # noqa: E402

STATIC = HERE / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the heavy assets once; keep the server up even if setup is incomplete."""
    try:
        app.state.assets = retrieval.load_assets()
        app.state.error = None
    except Exception as exc:  # missing artifacts, broken parquet, ...
        app.state.assets = None
        app.state.error = str(exc)
        print(f"[webapp] assets not loaded: {exc}")
    yield


app = FastAPI(title="Pinoy Recipe RAG", version="1.0.0", lifespan=lifespan)

Method = Literal["overlap", "bm25", "dense", "hybrid"]


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    method: Method = "hybrid"
    k: int = Field(default=retrieval.TOP_K, ge=1, le=10)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatIn(BaseModel):
    pantry: str = Field(min_length=1, max_length=2000)
    messages: list[ChatTurn] = Field(min_length=1)
    method: Method = "hybrid"
    focus_row: int | None = Field(default=None, ge=0)
    k: int = Field(default=retrieval.TOP_K, ge=1, le=10)
    include_pepper: bool = False
    include_sugar: bool = False
    extra_staples: list[str] = Field(default_factory=list, max_length=20)


def assets_or_503():
    assets = app.state.assets
    if assets is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.error or "Recipe data is not loaded.",
        )
    return assets


def _chunk_text(text: str, words: int = 3):
    tokens = re.findall(r"\S+\s*", text)
    for start in range(0, len(tokens), words):
        yield "".join(tokens[start : start + words])


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class AnswerValidationError(RuntimeError):
    """Raised when the language model cannot be used for a response."""


def generate_validated_answer(
    messages: list[dict],
    card: dict,
    pantry: list[str],
    staples: set[str],
    lookup: dict,
) -> tuple[str, str, str | None]:
    """Generate an answer, retry once, then return the source-only card."""
    providers = [False]
    if prompts.cloud_configured() and prompts.local_fallback_configured():
        providers.append(True)
    provider_fallback = None

    for local_fallback in providers:
        attempt_messages = messages
        for attempt in range(2):
            try:
                generated = "".join(
                    prompts.generate(attempt_messages, local_fallback=local_fallback)
                )
            except prompts.LLMUnavailable:
                if not local_fallback and len(providers) > 1:
                    provider_fallback = "local"
                    break
                raise

            rendered, shape_valid = prompts.render_adapted_answer(generated, card)
            passed, violations = validate_adapted_output(
                rendered,
                card,
                pantry,
                staples=staples,
                lookup=lookup,
            )
            if shape_valid and passed:
                validation = "retried" if attempt else "passed"
                return rendered, validation, provider_fallback
            if attempt == 0:
                issues = []
                if not shape_valid:
                    issues.append(
                        f"Output exactly {len(card.get('steps', ()))} numbered steps."
                    )
                if violations:
                    issues.append(
                        "Remove these invalid ingredient mentions: "
                        + ", ".join(violations)
                        + "."
                    )
                attempt_messages = [
                    *messages,
                    {"role": "assistant", "content": generated},
                    {
                        "role": "user",
                        "content": (
                            "Your previous response failed recipe-safety validation. "
                            + " ".join(issues)
                            + " Return the requested format again. Do not add any "
                            "ingredient that is not listed in USER_INGREDIENTS, "
                            "STAPLES, or the fixed adapted card."
                        ),
                    },
                ]
            else:
                extractive_card, _ = prompts.render_adapted_answer("", card)
                return extractive_card, "fell_back_to_card", provider_fallback

    raise AnswerValidationError("No language model provider was available.")


def generate_unvalidated_answer(
    messages: list[dict],
) -> tuple[str, str | None]:
    """Generate an LLM answer, trying the configured local provider if needed."""
    try:
        return "".join(prompts.generate(messages)), None
    except prompts.LLMUnavailable:
        if prompts.cloud_configured() and prompts.local_fallback_configured():
            return "".join(
                prompts.generate(messages, local_fallback=True)
            ), "local"
        raise


@app.get("/api/health")
def health(fresh: bool = False):
    assets = app.state.assets
    return {
        "ok": assets is not None,
        "error": app.state.error,
        "recipes": len(assets.df) if assets is not None else 0,
        "ollama": prompts.ollama_info(force=fresh),
        "llm_model": prompts.llm_model(),
        "embed_model": retrieval.EMBED_MODEL,
    }


@app.post("/api/search")
def api_search(body: SearchIn):
    assets = assets_or_503()
    hits, canon, unmapped = retrieval.search(assets, body.query, body.method, body.k)
    _, corrections, _ = retrieval.resolve_query(body.query, assets.lookup)
    return {
        "method": body.method,
        "normalized": canon,
        "corrections": corrections,
        "unmapped": unmapped,
        "no_match": not bool(hits),
        "reason": "No recipe matched the recognized ingredients." if not hits else None,
        "recipes": retrieval.summarize_hits(assets, hits, canon),
    }


@app.post("/api/chat")
def api_chat(body: ChatIn):
    assets = assets_or_503()
    turns = [turn.model_dump() for turn in body.messages]
    last_user = next(
        (turn["content"] for turn in reversed(turns) if turn["role"] == "user"),
        body.pantry,
    )
    focus_row = (
        body.focus_row
        if body.focus_row is not None and body.focus_row < len(assets.df)
        else None
    )

    # Query understanding. The pantry ACCUMULATES across the conversation: when
    # the user later says "actually i now have pork as well", pork joins the
    # canonical pantry so ranking, matched/missing facts, and the displayed
    # card all reflect the current state, not the first message.
    user_texts = [turn["content"] for turn in turns if turn["role"] == "user"]
    pantry_texts = [body.pantry] + [text for text in user_texts[1:] if text != body.pantry]
    pantry_canon, pantry_unmapped = retrieval.accumulate_pantry(assets.lookup, pantry_texts)
    corrections = {}
    for text in pantry_texts:
        _, found_corrections, _ = retrieval.resolve_query(text, assets.lookup)
        corrections.update(found_corrections)
    constraints = retrieval.merge_constraints(assets.lookup, pantry_texts)
    pantry_expanded = retrieval.expand_pantry(assets, pantry_canon)

    search_text = retrieval.retrieval_query(body.pantry, last_user, assets.lookup)

    # Apply diet, total-time, and dish-type masks before retrieval ranking.
    category_universe = None
    if constraints["category"]:
        category_universe = retrieval.category_positions(assets.df, constraints["category"])
    filter_positions = None
    if constraints["diet"] or constraints["max_minutes"] is not None:
        filter_positions = retrieval.mask_positions(
            retrieval.build_mask(
                assets.df,
                diet=constraints["diet"],
                max_minutes=constraints["max_minutes"],
            )
        )
    if category_universe is not None:
        if filter_positions is None:
            filter_positions = category_universe
        else:
            allowed = set(filter_positions)
            filter_positions = [pos for pos in category_universe if pos in allowed]

    pool_k = min(30, len(assets.df))
    hits, _, _ = retrieval.search(
        assets, search_text, body.method, pool_k,
        restrict_positions=filter_positions,
    )
    hits, constraint_report = retrieval.apply_constraints(assets, hits, pantry_expanded, constraints)
    # Keep retrieval results fixed; grounding ranks those hits before pantry fit
    # is used as the final tie-breaker.
    hits = retrieval.rank_by_pantry_fit(assets, hits, pantry_expanded)

    # Keep match quality separate from source-grounded cookability ranking.
    strict = detect_strict_pantry(pantry_texts)
    staples = get_staples(
        include_pepper=body.include_pepper,
        include_sugar=body.include_sugar,
        extra=body.extra_staples,
        allergens=constraints.get("allergens", ()),
    )
    ranked_cards = rank_cookability(
        [(assets.df.iloc[pos], score) for pos, score in hits],
        pantry_expanded,
        strict=strict,
        staples=staples,
        allergens=constraints.get("allergens", ()),
        parents=assets.parents,
        lookup=assets.lookup,
        user_ingredients=pantry_canon,
    )
    ranked_cards = ranked_cards[: body.k]
    if ranked_cards:
        hits = [
            (int(item["row"].name), item["score"])
            for item in ranked_cards
        ]

    recipes = retrieval.summarize_hits(assets, hits, pantry_expanded)
    versions = (
        retrieval.version_cards(
            assets, hits[0][0], pantry_expanded,
            allowed_positions=filter_positions,
        )
        if hits else []
    )
    more_count = max(0, len(hits) - 1)
    if not hits:
        if filter_positions is not None and not filter_positions:
            no_match_reason = "No recipes pass the selected diet, time, or dish-type filters."
        elif not pantry_canon:
            no_match_reason = "No pantry ingredients were recognized."
        else:
            no_match_reason = "No recipe matched the recognized ingredients and selected filters."
    else:
        no_match_reason = None

    # How honestly the answer must speak: retrieval always returns SOMETHING,
    # so a dish that shares nothing with the pantry must be offered as the
    # closest alternative, not presented as a confident recommendation.
    match_quality = (
        classify_match(assets.df.iloc[hits[0][0]], pantry_expanded) if hits else "none"
    )
    constraint_report["match"] = match_quality
    constraint_report["match_quality"] = match_quality
    constraint_report["strict"] = strict

    # When nothing canonicalized, the honest message should NAME what the
    # system did not recognize instead of a vague "those ingredients".
    if match_quality == "none" and not pantry_unmapped:
        _, raw_unmapped = retrieval.parse_query(search_text, assets.lookup)
        pantry_unmapped = [t for t in raw_unmapped if len(t) > 2]

    # Honest pantry description for the prompt: the first message plus the
    # ingredients the user mentioned later in the conversation.
    first_canon, _ = retrieval.parse_query(body.pantry, assets.lookup)
    later = [c for c in pantry_canon if c not in first_canon]
    pantry_display = body.pantry
    if later:
        pantry_display += f" (also mentioned later: {', '.join(later)})"

    adapted_card = None
    cookability_tier = None
    if hits:
        adapted_card = ranked_cards[0]["adapted_card"]
        cookability_tier = adapted_card["cookability_tier"]
        constraint_report["cookability_tier"] = cookability_tier

    info = prompts.ollama_info()
    meta = {
        "normalized": pantry_canon,
        "corrections": corrections,
        "unmapped": pantry_unmapped,
        "recipes": recipes,
        "versions": versions,
        "constraints": constraint_report,
        "more_count": more_count,
        "method": body.method,
        "no_match": not bool(hits),
        "reason": no_match_reason,
        "match_quality": match_quality,
        "cookability_tier": cookability_tier,
        "strict": strict,
        "model": info.get("model") or None,
        "provider": info.get("provider"),
    }

    def stream():
        yield _sse("meta", {**meta, "mode": "llm", "status": "thinking"})

        try:
            messages = prompts.build_chat_messages(
                assets,
                pantry_display,
                hits,
                pantry_expanded,
                turns,
                focus_row=focus_row,
                constraints=constraint_report,
                match_tier=match_quality,
                unmapped=pantry_unmapped,
                adapted_card=adapted_card if match_quality != "none" else None,
                staples=sorted(staples),
            )
            if adapted_card is not None and match_quality != "none":
                generated, validation, provider_fallback = generate_validated_answer(
                    messages,
                    adapted_card,
                    pantry_expanded,
                    staples,
                    assets.lookup,
                )
            else:
                generated, provider_fallback = generate_unvalidated_answer(
                    messages
                )
                validation = "passed"
            for piece in _chunk_text(generated):
                yield _sse("token", {"text": piece})
        except (prompts.LLMUnavailable, AnswerValidationError, ValueError) as exc:
            yield _sse("error", {"message": str(exc)})
            yield _sse("done", {
                "mode": "llm", "ok": False, "validation": "failed",
                "provider_fallback": None,
            })
            return
        yield _sse("done", {
            "mode": "llm",
            "ok": True,
            "validation": validation,
            "provider_fallback": provider_fallback,
            "model": prompts.llm_model(local_fallback=provider_fallback == "local"),
        })

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
def index():
    # no-cache = always revalidate, never serve a stale page shell. The HTML
    # itself is tiny, and freshness here guarantees the ?v= asset links are
    # always current, so styles/app.js can never be torn from their markup.
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="127.0.0.1", port=8000)

