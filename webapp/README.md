# Web interface — Lutong Bahay

A chat-first web UI for the Pinoy Recipe RAG pipeline. Request handling lives in
`webapp/`; deterministic pantry adaptation is shared from `src/`.

```
webapp/
├─ app.py                 FastAPI entry point (routes + SSE streaming)
├─ retrieval.py           parquet -> assets -> hybrid hits -> recipe cards
├─ prompts.py             hits -> fixed-card prompt -> validated answer (Ollama)
├─ requirements.txt       FastAPI, uvicorn, python-dotenv, retrieval dependencies
├─ static/
│  ├─ index.html
│  ├─ styles.css
│  └─ app.js
└─ tools/
   ├─ mock_ollama.py      fake Ollama server for testing without Ollama
   └─ list_cloud_models.py list names accepted by Ollama Cloud's direct API
```

## Quick start

From the repository root, with `.venv` activated:

```powershell
pip install -r webapp/requirements.txt

# Terminal 1 — start Ollama if it is not already running
ollama serve

# Terminal 2
uvicorn app:app --app-dir webapp --reload --port 8000
```

Open <http://localhost:8000>.

## Ollama configuration

Copy `.env.example` to `.env` and set `OLLAMA_API_KEY` there for Cloud mode.
The key is loaded by the server only; it is not returned by health/chat routes,
included in SSE, or printed in errors. Cloud requests always target
`https://ollama.com` when the key is set. Set `LUTONG_LLM_MODEL` to an exact
name returned by:

```powershell
python webapp/tools/list_cloud_models.py
```

The script calls `GET https://ollama.com/api/tags` and prints only the model
names. Direct API model names can differ from CLI `:cloud` names, so use the
returned name as-is. Without `OLLAMA_API_KEY`, the app uses local Ollama at
`LUTONG_LLM_HOST` (default `http://localhost:11434`) and retains the existing
local model default. If Cloud fails, configure `OLLAMA_LOCAL_MODEL` and
optionally `OLLAMA_LOCAL_HOST` for a local fallback. If no configured model is
available, chat returns an error instead of a deterministic answer.
`LUTONG_LLM_TIMEOUT` sets the request timeout (default: 120 seconds). If a
generation still exceeds it, the chat reports that timeout and asks you to
prompt again. Restart the server after changing this setting.

The app reads these local artifacts (already produced by the notebooks):

```
data/processed/cleaned_recipes.parquet
data/processed/alias_map.json
data/processed/recipe_vecs_multilingual-e5-small.npy
```

If the embedding cache is missing, `rag.py` rebuilds it on first start, exactly
like notebook 04. The parquet and alias map must exist — run notebooks 01 and
02 if they don't.

## How the interface works

- **Horizontal chat layout** — conversation list on the left, chat in the middle.
  The sidebar collapses with the toggle button in the header (the choice is
  remembered in `localStorage`); on phones it becomes a slide-over drawer.
- **Multi-turn** — the first message is your pantry ("may sitaw, bawang, at manok
  ako"). Follow-ups ("pick the fastest one", "show the steps") are sent with the
  whole conversation, so the model can answer in context.
- **Query understanding** — apart from ingredients, the parser reads the
  **time budget** ("i only have half an hour", "isang oras lang", "45 minutes
  max"), the **lifestyle** ("vegetarian", "vegan", "pescatarian", "gulay lang"),
  and applies them as filters with honest fallback ("no vegetarian match —
  closest shown").
- **Cuts and specifics** — "pork belly" / "liempo" / "kasim" map to the exact
  cut and also expand to their parent (`pork`), so if the dataset has a belly
  dish you get it, and otherwise the closest pork dish — and a generic "pork"
  pantry still matches belly recipes. Fish types (bangus, tilapia, galunggong,
  tulingan…) fall back to `fish` the same way.
- **Fixed retrieval** — the UI always uses the notebook's `hybrid` retriever. There
  is no method picker, so the interface shows the pipeline as intended.
- **One recipe at a time** — the answer shows only the most relevant recipe.
  More appears when the top dish has **other versions** (pork adobo style,
  auto-detected by dish name) or when you click **"Show more recipes"** / ask
  "show me more recipes" in chat.
- **Source-grounded adaptation** — adapted steps are trimmed from the retrieved
  recipe's original sentences and retain recipe/sentence provenance. The app
  does not add generic preparation or cooking steps; when no source sentence
  cooks the main ingredient, it says so and identifies the closest reference.
  Raw ingredient lines that do not map, or map to ingredients missing from the
  cleaned canonical list, are treated as unknown core ingredients, so those
  recipes cannot be presented as complete matches. This is a conservative
  runtime guard; alias gaps and noisy raw text can also be flagged. It does not
  modify the cleaned data, notebooks, or shared alias map.
- **Recipe cards** — clicking the card opens a rounded modal with pantry-owned
  ingredients and a method reference, without a missing-ingredient shopping list.
- **Keep chatting while reading** — "Open in side panel" docks the same recipe
  as a right-hand column, so the chat stays usable. Follow-ups sent while a
  recipe is open are focused on that recipe.
- **Look and feel** — the "Sunfruit Summer" palette (lime, sunflower yellow,
  orange, pink on cream) taken from the group's mood board, with the pixel rat
  pizza sticker as the mascot: app icon, assistant avatar, and page cursor
  (`webapp/static/rat-pizza.png`, `webapp/static/cursor.png`).

The alias map itself lives in `src/alias_map.py` (the maintained source of
truth). Query-side aliases (isda -> fish, kasim -> pork shoulder, bihon ->
rice noodles, ...) apply immediately after regenerating
`data/processed/alias_map.json` via `write_alias_map()`. Corpus-side coverage
of the new canonicals (galunggong, miso, hotdog, ...) lands when notebooks 01
and 02 are re-run on the improved map.

## The NLP mechanism lives in `src/`, not in the webapp

The query-understanding engine is a project module, so the notebooks and the
interface share exactly the same tokenisation:

- `src/ingredient_utils.py` — phrase splitting, longest-first canonical
  matching, and `parse_query` for raw pantry text (English/Tagalog/Taglish)
- `src/query_understanding.py` — time budgets (half an hour, isang oras, and
  "no time limit"), diets with negation ("no longer a vegetarian" clears the
  tag; most recent statement wins), dish types (soup, stew, breakfast,
  noodles, grilled, dessert...), allergies (with seafood/dairy/egg/peanut
  groups), pantry accumulation across a conversation, constraint filtering,
  and pantry-fit ranking
- `src/dish_groups.py` — version grouping and per-recipe facts
- `src/alias_map.py` — the canonical ingredient lexicon and parent links

The webapp imports these shared modules rather than defining duplicate
canonicalization and adaptation logic. To try query understanding without the
interface:

```powershell
python examples/query_understanding_demo.py
python examples/query_understanding_demo.py "i want a soup, under 30 minutes"
```


## LLM-only chat

Chat always uses the configured Ollama provider, including follow-up questions
and cases where retrieval finds no recipe. If the cloud provider fails and a
local fallback is configured, the app tries that model. If all configured
providers fail, the SSE response reports an error; it never substitutes a
deterministic answer. Retrieval (`/api/search`) remains local and does not need
Ollama.

## Testing without a production model

Use the local mock Ollama server to exercise the `ollama.chat` client path:

```powershell
# Terminal 1
python webapp/tools/mock_ollama.py --port 11435

# Terminal 2
$env:LUTONG_LLM_HOST = "http://localhost:11435"
$env:LUTONG_LLM_MODEL = "mock:latest"
uvicorn app:app --app-dir webapp --reload --port 8000
```

The health pill should read **Ollama ready**. The answer is canned by the mock,
but the streaming protocol, error handling, and rendering are real. Use
`--require-auth --scenario unauthorized`, `--scenario rate_limit`,
`--scenario timeout`, or `--scenario bad` to exercise cloud and generation
failure handling without contacting Ollama Cloud.

For a groupmate's local Ollama, set the app-specific `LUTONG_LLM_HOST` to her
machine's URL. This avoids inheriting the Ollama CLI's `OLLAMA_HOST` setting.

## API

| Endpoint | Body | Returns |
|---|---|---|
| `GET /api/health?fresh=1` | — | assets loaded, recipe count, Ollama host/models (`fresh` skips the 5 s probe cache) |
| `POST /api/search` | `{query, method, k}` | normalized ingredients + recipe cards |
| `POST /api/chat` | `{pantry, messages, focus_row?, k?}` | LLM-generated SSE stream: `meta`, `token`, `error`, `done` |

`method` is `hybrid`, `overlap`, `bm25`, or `dense` (`/api/search` only).
`messages` is the visible conversation, including the newest user turn; the
backend swaps the first pantry turn for the retrieval context prompt.

Recipe cards in `meta.recipes` retain `matched` and `missing` internally for
ranking and validation. The UI shows adapted pantry state, not missing-item
counts or shopping lists.

Example:

```powershell
curl.exe -s http://localhost:8000/api/chat `
  -H "Content-Type: application/json" `
  -d '{\"pantry\":\"may sitaw, bawang, at manok ako\",\"messages\":[{\"role\":\"user\",\"content\":\"may sitaw, bawang, at manok ako\"}]}'
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Pill says **setup needed** | Run notebooks 01 and 02, then restart the app. |
| Pill says **Ollama unavailable** | Start Ollama with `ollama serve`, then click the pill to re-check. |
| Pill says **model missing** | Check `LUTONG_LLM_MODEL` and use the exact model name returned by the cloud listing script; for local mode, pull the configured local model. |
| First start is slow | SentenceTransformer + embeddings load once at startup. |
| Port already in use | Change `--port 8000`. |

## Code boundaries

- Retrieval algorithms remain in `webapp/retrieval.py`; the BM25, dense, and
  hybrid paths are unchanged.
- Pantry steps, coverage, upgrades, and validation are built in
  `src/pantry_adapt.py` and used by the webapp.
- SSE event names remain `meta`, `token`, `error`, and `done`; answer tokens
  are buffered until generation validation completes.
