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
data/processed/ and calls Ollama if it is available.
"""

from __future__ import annotations

import sys
import time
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

import demo  # noqa: E402
import prompts  # noqa: E402
import retrieval  # noqa: E402
from query_understanding import classify_match  # noqa: E402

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
Mode = Literal["auto", "demo", "llm"]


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
    mode: Mode = "auto"
    focus_row: int | None = Field(default=None, ge=0)
    k: int = Field(default=retrieval.TOP_K, ge=1, le=10)


def assets_or_503():
    assets = app.state.assets
    if assets is None:
        raise HTTPException(
            status_code=503,
            detail=app.state.error or "Recipe data is not loaded.",
        )
    return assets


@app.get("/api/health")
def health(fresh: bool = False):
    assets = app.state.assets
    return {
        "ok": assets is not None,
        "error": app.state.error,
        "recipes": len(assets.df) if assets is not None else 0,
        "ollama": prompts.ollama_info(force=fresh),
        "llm_model": prompts.LLM_MODEL,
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

    # A follow-up that adds ingredients or constraints is a pantry update and
    # deserves a fresh recommendation; other follow-ups are questions about
    # the current recommendation.
    updated = is_followup = False
    last_additions: list[str] = []
    if len(pantry_texts) > 1:
        is_followup = True
        updated = retrieval.pantry_changed(
            assets.lookup, pantry_texts[:-1], pantry_texts
        )
        if updated:
            prior_canon, _ = retrieval.accumulate_pantry(assets.lookup, pantry_texts[:-1])
            last_canon, _ = retrieval.parse_query(last_user, assets.lookup)
            last_additions = [c for c in last_canon if c not in prior_canon]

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
    # Prefer candidates using pantry ingredients beyond staples, then minimize
    # missing ingredients and use retrieval score as a later tie-breaker.
    hits = retrieval.rank_by_pantry_fit(assets, hits, pantry_expanded)[: body.k]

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
    match_tier = (
        classify_match(assets.df.iloc[hits[0][0]], pantry_expanded) if hits else "none"
    )
    constraint_report["match"] = match_tier

    # When nothing canonicalized, the honest message should NAME what the
    # system did not recognize instead of a vague "those ingredients".
    if match_tier == "none" and not pantry_unmapped:
        _, raw_unmapped = retrieval.parse_query(search_text, assets.lookup)
        pantry_unmapped = [t for t in raw_unmapped if len(t) > 2]

    # Honest pantry description for the prompt: the first message plus the
    # ingredients the user mentioned later in the conversation.
    first_canon, _ = retrieval.parse_query(body.pantry, assets.lookup)
    later = [c for c in pantry_canon if c not in first_canon]
    pantry_display = body.pantry
    if later:
        pantry_display += f" (also mentioned later: {', '.join(later)})"

    info = prompts.ollama_info()
    use_llm = body.mode == "llm" or (
        body.mode == "auto" and info["available"] and info["has_model"]
    )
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
    }

    def stream():
        if not hits:
            yield demo.sse("meta", {**meta, "mode": "demo"})
            if filter_positions is not None and not filter_positions:
                text = "No recipes pass the selected diet, time, or dish-type filters."
            elif not pantry_canon:
                text = "I couldn't identify any pantry ingredients. Try naming ingredients such as tofu, chicken, or tomatoes."
            else:
                text = "I couldn't find a recipe matching those ingredients and filters. Try adding an ingredient or relaxing a filter."
            for piece in demo.chunk_text(text):
                yield demo.sse("token", {"text": piece})
                time.sleep(0.012)
            yield demo.sse("done", {"mode": "demo", "ok": True})
            return

        if not use_llm:
            yield demo.sse("meta", {**meta, "mode": "demo"})
            if is_followup and not updated:
                text = demo.demo_followup(
                    assets, hits, pantry_expanded, last_user, focus_row
                )
            else:
                # A pantry update ("actually i now have pork as well") gets a
                # fresh recommendation against the accumulated pantry, exactly
                # like a first turn, and says what was added so the user can
                # see the update registered.
                text = demo.demo_answer(
                    assets, hits, pantry_expanded,
                    constraints=constraint_report, more_count=more_count,
                    pantry_additions=last_additions if updated else (),
                    match_tier=match_tier, unmapped=pantry_unmapped,
                )
            for piece in demo.chunk_text(text):
                yield demo.sse("token", {"text": piece})
                time.sleep(0.012)
            yield demo.sse("done", {"mode": "demo", "ok": True})
            return

        yield demo.sse("meta", {**meta, "mode": "llm"})
        if not info["available"]:
            yield demo.sse(
                "error",
                {
                    "message": (
                        f"Ollama is not reachable at {info['host']}. "
                        "Start it with 'ollama serve' and try again."
                    )
                },
            )
            yield demo.sse("done", {"mode": "llm", "ok": False})
            return
        if not info["has_model"]:
            yield demo.sse(
                "error",
                {
                    "message": (
                        f"Ollama is running, but {prompts.LLM_MODEL} is not pulled. "
                        f"Run: ollama pull {prompts.LLM_MODEL}"
                    )
                },
            )
            yield demo.sse("done", {"mode": "llm", "ok": False})
            return

        try:
            messages = prompts.build_chat_messages(
                assets,
                pantry_display,
                hits,
                pantry_expanded,
                turns,
                focus_row=focus_row,
                constraints=constraint_report,
                match_tier=match_tier,
                unmapped=pantry_unmapped,
            )
            for piece in prompts.generate(messages):
                yield demo.sse("token", {"text": piece})
        except (prompts.LLMUnavailable, ValueError) as exc:
            yield demo.sse("error", {"message": str(exc)})
            yield demo.sse("done", {"mode": "llm", "ok": False})
            return
        yield demo.sse("done", {"mode": "llm", "ok": True})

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

