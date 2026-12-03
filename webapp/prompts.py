"""LLM prompt construction and the Ollama call for the web interface.

Split from the original rag.py so each file has one job:
    retrieval.py   parquet -> assets -> hybrid hits -> JSON cards
    prompts.py     hits -> LLM prompt -> streamed answer               (this file)

The prompt makes the LLM a presenter, not a decider: retrieval + pantry fit
already chose the [Primary recipe] the interface displays, and the model is
told to present exactly that. Backups are only mentioned on request.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Iterator, Sequence
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from retrieval import Assets, recipe_facts as version_facts, version_cards  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

DEFAULT_LOCAL_MODEL = "llama3.2:3b"
LLM_TIMEOUT = float(os.environ.get("LUTONG_LLM_TIMEOUT", "120"))
SEED = 42
GIVE_MATCH_HINTS = True


class LLMUnavailable(RuntimeError):
    """Raised when Ollama cannot answer (not running, model missing, ...)."""


SYSTEM_PROMPT = (
    "You are Lutong Pantry, a Filipino recipe assistant. "
    "Use only USER_INGREDIENTS plus STAPLES. For an adapted card, reword each "
    "fixed, source-backed step for clarity and in the user's language; do not "
    "add, remove, combine, split, or reorder steps, ingredients, or cooking "
    "techniques. Never add quantities or times. A swap must be genuinely "
    "different, commonly available, and already owned. Never say buy or get. "
    "Never refuse a tiny pantry. Reply in the user's language."
)
TASK_MATCH = (
    "2. Report the matched and missing ingredients exactly as listed in the context for the recommended recipe."
    if GIVE_MATCH_HINTS
    else "2. List the matched ingredients (the user has them) and the missing ingredients."
)


def _context_block(assets: Assets, pos: int, query_canon: Sequence[str], label: str, max_chars: int) -> str:
    """One recipe as prompt context, with deterministic match hints."""
    row = assets.df.iloc[pos]
    hint = ""
    time_txt = str(row.get("total_time", "")).strip() or "not stated"
    if GIVE_MATCH_HINTS:
        facts = version_facts(row, query_canon)
        matched = facts["matched"]
        missing = facts["missing"]
        hint = (
            f"\nMatched ingredients (the user has): {', '.join(matched) or 'none'}"
            f"\nMissing ingredients: {', '.join(missing) or 'none'}"
        )
    return (
        f"{label} {row['recipe_name']}\n"
        f"Total time: {time_txt}\n"
        f"Ingredients: {row['ingredients']}{hint}\n"
        f"Instructions: {str(row['instructions'])[:max_chars]}"
    )


def format_context(
    assets: Assets,
    hits,
    query_canon: Sequence[str],
    max_chars: int = 1200,
    extra_rows: Sequence[int] = (),
) -> str:
    """Render retrieved recipes for the prompt, plus an optional focused recipe.

    The first hit is the PRIMARY recipe the interface displays; the rest are
    backups the model may only mention when the user asks for more options.
    """
    blocks = []
    for number, (pos, _) in enumerate(hits, start=1):
        label = "[Primary recipe]" if number == 1 else f"[Backup recipe {number}]"
        blocks.append(_context_block(assets, pos, query_canon, label, max_chars))
    hit_positions = {pos for pos, _ in hits}
    for pos in extra_rows:
        if pos is not None and pos not in hit_positions:
            blocks.append(_context_block(assets, pos, query_canon, "[Focused recipe]", max_chars))
    return "\n\n".join(blocks)


def _constraint_prompt(constraints: dict | None) -> str:
    """One prompt line describing the user's filters, if any."""
    if not constraints:
        return ""
    parts = []
    if constraints.get("diet"):
        parts.append(f"The user is {constraints['diet']}.")
    if constraints.get("max_minutes") is not None:
        parts.append(f"The user has at most {constraints['max_minutes']} minutes to cook.")
    if constraints.get("category"):
        parts.append(f"The user asked for a {constraints['category']} dish.")
    if constraints.get("allergens"):
        parts.append(
            "The user is allergic to: "
            + ", ".join(constraints["allergens"])
            + ". Never recommend those."
        )
    if constraints.get("diet_fallback"):
        parts.append(
            "No fully diet-friendly recipe matched, so the closest one is included; "
            "say so honestly."
        )
    if constraints.get("time_fallback"):
        parts.append(
            "No recipe fits the time budget, so the fastest close match is included; "
            "say so honestly."
        )
    if constraints.get("category_fallback"):
        parts.append(
            "No matching dish of that type exists, so the closest one is included; "
            "say so honestly."
        )
    if constraints.get("allergen_fallback"):
        parts.append(
            "Every close match contains the allergens; say so honestly and tell "
            "the user to adapt the recipe."
        )
    return ("\n" + "\n".join(parts) + "\n") if parts else ""


def _primary_note(assets: Assets, hits, query_canon: Sequence[str]) -> str:
    """Tell the model which recipe the interface is showing as the top card.

    Retrieval + pantry fit already picked the best match deterministically;
    the model's job is to present it, not to re-decide. Without this line the
    model may recommend a different context recipe than the displayed card.
    """
    if not hits:
        return ""
    facts = version_facts(assets.df.iloc[hits[0][0]], query_canon)
    return (
        "The [Primary recipe] above is the recommendation the interface is already "
        f"showing the user: '{facts['name']}'. Present that dish as your "
        "recommendation. The [Backup recipe] entries are NOT recommendations — "
        "mention them only if the user explicitly asks for more options."
    )


def _context_prompt(
    pantry: str,
    query_canon: Sequence[str],
    context: str,
    with_tasks: bool,
    constraints: dict | None = None,
    versions_note: str = "",
    primary_note: str = "",
    match_note: str = "",
    adapted_card: dict | None = None,
    staples: Sequence[str] = (),
) -> str:
    base = (
        f"USER_INGREDIENTS: {pantry}\n"
        f"STAPLES: {', '.join(staples) or 'salt, water, cooking oil'}\n"
        f"(Normalized ingredient names: {', '.join(query_canon) or 'none recognized'})\n"
        + _constraint_prompt(constraints)
        + f"\nContext recipes:\n{context}"
    )
    if versions_note:
        base += f"\n\n{versions_note}"
    if primary_note:
        base += f"\n\n{primary_note}"
    if match_note:
        base += f"\n\n{match_note}"
    if adapted_card:
        owned_swaps = ", ".join(
            f"{swap['missing']} -> {swap['replacement']} (owned)"
            for swap in adapted_card.get("pantry_substitutes", ())
        ) or "none"
        fixed_steps = "\n".join(
            f"{number}. [source_recipe_id={step['source_recipe_id']}; "
            f"source_sentence_index={step['source_sentence_index']}] {step['text']}"
            for number, step in enumerate(adapted_card.get("steps", ()), start=1)
        )
        upgrades = adapted_card.get("upgrade_ingredients", ())
        not_used = adapted_card.get("not_used_ingredients", ())
        base += (
            "\n\nCODE-BUILT ADAPTED CARD:\n"
            f"[NAME] {adapted_card['adapted_name']}\n"
            f"[USE] {', '.join(adapted_card['usable_ingredients']) or 'pantry staples'}\n"
            f"[NOT_USED] {', '.join(not_used) or 'none'}\n"
            f"[STEPS]\n{fixed_steps}\n"
            f"[CHANGED] {adapted_card['adaptation_note']}\n"
            f"Owned pantry substitutes: {owned_swaps}\n"
            f"Cookability tier: {adapted_card['cookability_tier']}\n"
            "Rewrite only the fixed steps below for clarity and in the user's language. "
            "Keep exactly the same number and order of steps, ingredients, and cooking "
            "techniques. Do not invent, combine, split, remove, or rearrange steps, "
            "and do not add a cooking action, ingredient, quantity, or time. The code "
            "controls the name, use list, not-used list, what-changed text, and optional "
            "upgrade.\n"
            + (
                "[UPGRADE] Next time, you could add "
                + ", ".join(upgrades)
                + ".\n"
                if upgrades else "There is no [UPGRADE] block.\n"
            )
        )
    base += (
        "\n\nFORMAT (for an adapted card):\n"
        "[NAME] one short dish name\n[USE] repeat the exact use list\n"
        "[NOT_USED] repeat the exact not-used list\n[STEPS]\n"
        "1. Reword fixed step one\n[CHANGED] repeat the provided explanation\n"
        "[UPGRADE] only if the card provides one. Do not emit any other labels."
    )
    if not with_tasks:
        return base + "\n\nUse only these recipes. Answer the user's latest message."

    return base + (
        "\n\nTasks:\n"
        "1. Present the code-built adapted dish honestly. The retrieved recipe is only "
        "a technique reference. Up to 3 references may be used; do not recommend one "
        "as an exact match unless the card says it fits.\n"
        "2. Use only USER_INGREDIENTS plus STAPLES. Never say buy or get.\n"
        "3. For an adapted card, use exactly its fixed steps and same ingredients; "
        "reword only. Do not invent quantities or times, and preserve diet, allergy, "
        "and time constraints.\n"
        "4. Swaps are allowed only when the card names an owned pantry substitute."
    )


def _versions_note(
    assets: Assets,
    top_pos: int | None,
    pantry: Sequence[str],
    allowed_positions: Sequence[int] | None = None,
) -> str:
    """Tell the model when the top dish exists in several versions."""
    if top_pos is None:
        return ""
    versions = version_cards(
        assets, top_pos, pantry, limit=3, allowed_positions=allowed_positions
    )
    if not versions:
        return ""
    names = ", ".join(
        f"'{version['name']}' (~{version['time']})"
        for version in versions
    )
    return (
        "The recommended dish also has these other versions in the dataset: "
        f"{names}. You may mention them in one short line, but recommend only one."
    )


def _match_note(match_tier: str, unknown: str = "", primary_name: str = "") -> str:
    """Tell the model how honest to be about the quality of the match.

    A 3B model paraphrases instructions badly ("no recipe like Diniguan" for
    "no recipe like your request"), so the note hands it the opening sentence
    to use instead of describing one.
    """
    if match_tier == "none":
        listing = f" {unknown}" if unknown else " those ingredients"
        return (
            "IMPORTANT: the primary recipe shares NOTHING with the user's pantry. "
            "Open your answer with exactly this sentence and continue from it:\n"
            f"\"I don't have a recipe that uses{listing}. The closest thing I "
            f"can suggest is '{primary_name}'.\"\n"
            "Present the primary recipe as the closest alternative — never as a "
            "recommendation or as something the user asked for."
        )
    if match_tier == "partial":
        return (
            "IMPORTANT: this is a partial match. Open with the exact line:\n"
            "\"Heads up, this isn't an exact match.\"\n"
            "Then present the code-built adapted dish. Missing items may appear "
            "only in the optional upgrade line, never as required shopping."
        )
    return ""


def build_chat_messages(
    assets: Assets,
    pantry: str,
    hits,
    query_canon: Sequence[str],
    turns: Sequence[dict],
    focus_row: int | None = None,
    constraints: dict | None = None,
    match_tier: str = "match",
    unmapped: Sequence[str] = (),
    adapted_card: dict | None = None,
    staples: Sequence[str] = (),
) -> list[dict]:
    """Multi-turn prompt: pantry context first, then the real conversation.

    ``turns`` is the full visible conversation including the new user message.
    The first user turn is replaced by the pantry/context block so the model is
    not given the pantry twice.
    """
    turns = [turn for turn in turns if turn.get("content")]
    user_indexes = [i for i, turn in enumerate(turns) if turn.get("role") == "user"]
    if not user_indexes:
        raise ValueError("The conversation needs at least one user message.")

    last_user = user_indexes[-1]
    prior = turns[:last_user]
    new_text = turns[last_user]["content"]

    context = format_context(
        assets,
        hits,
        query_canon,
        extra_rows=(focus_row,) if focus_row is not None else (),
    )
    top_pos = hits[0][0] if hits else None
    versions_note = _versions_note(assets, top_pos, query_canon)
    unknown = ", ".join(item for item in unmapped if len(item) > 2)[:120]
    primary_name = (
        version_facts(assets.df.iloc[top_pos], query_canon)["name"] if top_pos is not None else ""
    )
    match_note = (
        _match_note(match_tier, unknown, primary_name)
        if hits
        else (
            "No recipe matched the user's pantry and selected filters. Do not invent "
            "a retrieved recipe or imply that one matched. Explain that no match was "
            "found and respond helpfully to the user's latest question."
        )
    )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if not prior:
        messages.append(
            {
                "role": "user",
                "content": _context_prompt(
                    pantry,
                    query_canon,
                    context,
                    with_tasks=True,
                    constraints=constraints,
                    versions_note=versions_note,
                    primary_note=_primary_note(assets, hits, query_canon),
                    match_note=match_note,
                    adapted_card=adapted_card,
                    staples=staples,
                ),
            }
        )
        return messages

    messages.append(
        {
            "role": "user",
            "content": _context_prompt(
                pantry,
                query_canon,
                context,
                with_tasks=False,
                constraints=constraints,
                versions_note=versions_note,
                match_note=match_note,
                adapted_card=adapted_card,
                staples=staples,
            ),
        }
    )
    # Drop the original pantry turn; it is represented by the context prompt.
    rest = prior[1:] if prior[0].get("role") == "user" else prior
    messages.extend({"role": turn["role"], "content": turn["content"]} for turn in rest)
    messages.append({"role": "user", "content": new_text})
    return messages


def render_adapted_answer(generated: str, card: dict) -> tuple[str, bool]:
    """Render a model's step rewording with code-owned headings and facts."""
    expected_steps = [step["text"] for step in card.get("steps", ())]
    marker = re.search(
        r"(?is)\[STEPS\](.*?)(?=\[(?:CHANGED|UPGRADE|NAME|USE)\]|$)",
        generated,
    )
    section = marker.group(1) if marker else generated
    step_lines = []
    for line in section.splitlines():
        if re.match(
            r"(?i)^\s*(?:\[?(?:NAME|USE|STEPS|CHANGED|UPGRADE)\]?|"
            r"(?:dish name|you'll use|numbered steps|optional one-line|what changed))\s*:?\s*$",
            line.strip(),
        ):
            continue
        match = re.match(r"^\s*\d+[.)]\s*(.+?)\s*$", line)
        if match and match.group(1).strip():
            step = match.group(1).strip()
            if re.search(
                r"(?i)\[(?:NAME|USE|STEPS|CHANGED|UPGRADE)\]|"
                r"(?:dish name|you'll use|numbered steps|optional one-line|what changed)\s*:",
                step,
            ):
                continue
            step_lines.append(step)

    shape_valid = len(step_lines) == len(expected_steps) and bool(expected_steps)
    if not shape_valid:
        step_lines = expected_steps

    lines = [
        str(card.get("adapted_name", "Adapted dish")),
        "",
        "You'll use: " + (", ".join(card.get("usable_ingredients", ())) or "pantry staples"),
    ]
    not_used = card.get("not_used_ingredients", ())
    if not_used:
        lines.extend(["", "Not used in this version: " + ", ".join(not_used)])
    lines.extend(["", "Steps:"])
    lines.extend(f"{number}. {step}" for number, step in enumerate(step_lines, start=1))
    lines.extend(["", "What changed: " + str(card.get("adaptation_note", ""))])
    upgrades = card.get("upgrade_ingredients", ())
    if upgrades:
        lines.extend(["", "Next time, you could add " + ", ".join(upgrades) + "."])
    return "\n".join(lines), shape_valid


def llm_config(*, local_fallback: bool = False) -> dict:
    """Resolve server-side provider configuration without exposing credentials."""
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if api_key and not local_fallback:
        return {
            "host": "https://ollama.com",
            "model": os.environ.get("LUTONG_LLM_MODEL", "").strip(),
            "api_key": api_key,
            "provider": "ollama_cloud",
        }
    if local_fallback:
        return {
            "host": os.environ.get("OLLAMA_LOCAL_HOST", "http://localhost:11434").strip(),
            "model": os.environ.get("OLLAMA_LOCAL_MODEL", "").strip(),
            "api_key": "",
            "provider": "local",
        }
    return {
        "host": os.environ.get("LUTONG_LLM_HOST", "http://localhost:11434").strip(),
        "model": os.environ.get("LUTONG_LLM_MODEL", "").strip() or DEFAULT_LOCAL_MODEL,
        "api_key": "",
        "provider": "local",
    }


def cloud_configured() -> bool:
    return bool(os.environ.get("OLLAMA_API_KEY", "").strip())


def local_fallback_configured() -> bool:
    return bool(os.environ.get("OLLAMA_LOCAL_MODEL", "").strip())


def llm_model(*, local_fallback: bool = False) -> str:
    return str(llm_config(local_fallback=local_fallback)["model"])


def generate(
    messages: list[dict],
    *,
    local_fallback: bool = False,
) -> Iterator[str]:
    """Stream Ollama tokens using a bounded timeout and server-only credentials."""
    try:
        import ollama
    except ImportError as exc:
        raise LLMUnavailable(
            "The 'ollama' Python package is not installed. Run: pip install ollama"
        ) from exc

    config = llm_config(local_fallback=local_fallback)
    if not config["model"]:
        raise LLMUnavailable("No model is configured for this provider.")

    host = str(config["host"]).strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    headers = {}
    if config["api_key"]:
        headers["Authorization"] = f"Bearer {config['api_key']}"

    try:
        client = ollama.Client(
            host=host.rstrip("/"),
            headers=headers,
            timeout=LLM_TIMEOUT,
        )
        for chunk in client.chat(
            model=str(config["model"]),
            messages=messages,
            stream=True,
            options={"temperature": 0, "seed": SEED, "num_predict": 750},
        ):
            piece = (chunk.get("message") or {}).get("content") or ""
            if piece:
                yield piece
    except Exception as exc:  # ollama raises its own connection/response errors
        if isinstance(exc, LLMUnavailable):
            raise
        raise LLMUnavailable(friendly_llm_error(exc)) from None


def ollama_host() -> str:
    """Return the active server URL (never an API key)."""
    host = str(llm_config()["host"]).strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.rstrip("/")


_OLLAMA_CACHE: dict[str, object] = {"at": 0.0, "host": None, "info": None}
_OLLAMA_TTL = 5.0


def ollama_info(timeout: float = 1.5, force: bool = False) -> dict:
    """Cheap readiness probe for the health endpoint and the UI banner.

    Results are cached for a few seconds: every chat turn asks whether Ollama is
    up, and probing a closed port would otherwise add a timeout to each request.
    """
    config = llm_config()
    host = ollama_host()
    now = time.monotonic()
    cached = _OLLAMA_CACHE["info"]
    cache_key = f"{host}|{config['model']}|{config['provider']}"
    if (
        not force
        and cached is not None
        and _OLLAMA_CACHE["host"] == cache_key
        and now - float(_OLLAMA_CACHE["at"]) < _OLLAMA_TTL
    ):
        return dict(cached)  # type: ignore[arg-type]

    if not config["model"]:
        info = {
            "available": True,
            "host": host,
            "models": [],
            "has_model": False,
            "model": "",
            "provider": config["provider"],
        }
        _OLLAMA_CACHE.update({"at": now, "host": cache_key, "info": info})
        return dict(info)

    headers = {}
    if config["api_key"]:
        headers["Authorization"] = f"Bearer {config['api_key']}"
    request = Request(f"{host}/api/tags", headers=headers)
    try:
        with urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except Exception:
        info = {
            "available": False,
            "host": host,
            "models": [],
            "has_model": False,
            "model": str(config["model"]),
            "provider": config["provider"],
        }
    else:
        models = [str(model.get("name", "")) for model in payload.get("models", [])]
        has_model = any(
            name == config["model"]
            or (
                config["provider"] == "local"
                and name == str(config["model"]) + ":latest"
            )
            for name in models
        )
        info = {
            "available": True,
            "host": host,
            "models": models,
            "has_model": has_model,
            "model": str(config["model"]),
            "provider": config["provider"],
        }

    _OLLAMA_CACHE.update({"at": now, "host": cache_key, "info": info})
    return dict(info)


def friendly_llm_error(exc: Exception) -> str:
    """Map provider failures to safe text that can never contain credentials."""
    status = getattr(exc, "status_code", None)
    response = getattr(exc, "response", None)
    status = status or getattr(response, "status_code", None)
    if status == 401:
        return "Ollama Cloud authentication failed."
    if status == 429:
        return "Ollama Cloud usage limit reached."
    if status is not None and 500 <= int(status) < 600:
        return "The Ollama service is temporarily unavailable."
    lowered = f"{type(exc).__name__} {exc}".lower()
    if "timed out" in lowered or "timeout" in lowered:
        return "The Ollama request timed out. Please prompt again."
    if isinstance(exc, (URLError, ConnectionError)) or any(
        word in lowered for word in ("connect", "connection", "refused", "network")
    ):
        return "The Ollama service could not be reached."
    return "The Ollama request failed."
