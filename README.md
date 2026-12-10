# Pinoy Recipe RAG

A retrieval-augmented generation (RAG) system that recommends Filipino recipes from the ingredients a user has. Queries can be written in English, Tagalog, or Taglish.

CMSC 197 mini-project.

## Pipeline

query -> embed -> retrieve top-k recipes -> prompt -> local LLM (Ollama)

- Dataset: [FILIPINO_RECIPES_2K](https://huggingface.co/datasets/joackimagno/FILIPINO_RECIPES_2K)
- Embeddings: `intfloat/multilingual-e5-small` (sentence-transformers)
- LLM: `llama3.2:3b` through Ollama (temperature 0, fixed seed)

## Setup (local)

1. Install [Ollama](https://ollama.com/download) and run `ollama pull llama3.2:3b`.
2. Create and activate a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   ```
3. Install the packages:
   ```
   pip install -r requirements.txt
   ```
4. Open `notebooks/pipeline.ipynb` and run the cells from the top.

## Language evaluation

In `notebooks/03_retrieval.ipynb`, run the evaluation cells to compare English,
Tagalog, and Taglish separately. The benchmark uses 300 generated pantry queries
(100 per language), with the same queries shared across overlap, BM25, dense,
and hybrid retrieval. It reports query ingredient-normalization precision,
recall, F1, and exact-match rate, plus retrieval hit rate, exact-target hit
rate, Precision@5, Recall@5, MRR@5, nDCG@5, and latency. These are synthetic
masked-ingredient results, not human-labeled real-user performance.

For end-to-end answer evaluation, start Ollama and run:

```powershell
python tools/evaluate_language_outputs.py --queries-per-language 10 --method hybrid
```

The script calls the production `/api/chat` endpoint and writes each response,
selected recipe, language, and built-in validation status to
`results/language_output_evaluation.csv`. Generated pantry prompts are capped at
six visible ingredients by default (`--max-visible-ingredients`), to avoid
unrealistically long synthetic queries. The script prints per-answer progress
and saves each completed answer immediately, so a later timeout does not erase
earlier results. If a query times out, the script continues to the other
queries, reports failures, and exits with a nonzero status. Resume an
incomplete run using the same options and output path plus `--resume`; answered
queries for that retrieval method are skipped, and failed or unanswered queries
are retried. Use a new `--output` path for a separate run, or `--overwrite` only
when you intend to replace an existing file. It leaves blank columns for human
ratings. Review the query, answer, and recommended recipe/card together, then
score each dimension independently. Use the `language` column to decide which
language mode the answer should follow.

#### Rating scale and detailed criteria

Use the full 1–5 scale for each dimension. Scores 2 and 4 are intermediate:
choose 2 when the answer is closer to the 1 anchor, and 4 when it is closer to
the 5 anchor.

**1. Language fidelity** — Judge whether the answer communicates naturally in
the query's language mode. Score the language used, not recipe correctness.

| Score | Anchor |
|---:|---|
| 1 | The answer is mostly in a different language from the query, or the wording is so unnatural that the meaning is difficult to understand. |
| 2 | There are frequent, distracting language mismatches or awkward constructions; only parts of the answer are easy to understand. |
| 3 | The answer is understandable, but noticeably switches to an unexpected language or has repeated awkward phrasing. |
| 4 | The answer follows the requested language mode and reads naturally overall, with only a small awkward phrase or unnecessary switch. |
| 5 | The answer is clear and natural in the requested language mode throughout. |

For **English**, expect clear English; familiar Filipino dish or ingredient
names may remain in Filipino. For **Tagalog**, expect understandable,
conversational Tagalog; common English culinary terms are acceptable when they
sound natural. For **Taglish**, expect a natural mixture of Tagalog and English.
Do not require a fixed percentage of either language or penalize ordinary
code-switching. For example, “May chicken at bawang ka, puwede kang magluto ng
chicken adobo” is a natural Taglish-style sentence. An English-only response to
that Taglish query is understandable but less faithful; consider a 3 or 4 based
on the rest of the response.

**2. Recommendation relevance** — Judge whether the suggested dish and advice
address the user's pantry query and stated constraints. Use the query and
recommended recipe/card as evidence. Do not automatically mark a different
recipe wrong just because it is not the synthetic `target_recipe`; another
recipe can still be a relevant recommendation.

| Score | Anchor |
|---:|---|
| 1 | No useful recommendation is given, or the dish is unrelated or clearly infeasible for the request. |
| 2 | The dish has little connection to the pantry or ignores a major stated constraint. |
| 3 | The dish is plausible, but overlooks an important pantry ingredient or constraint, or gives weak reasoning for its fit. |
| 4 | The dish is a good fit and respects the main constraints, with one minor mismatch or omission. |
| 5 | The recommendation directly answers the request, fits the pantry and all stated constraints, and explains the fit appropriately. |

**3. Ingredient grounding** — Verify claims against the user's query and the
recommended recipe/card captured by the evaluator. Judge whether ingredients
and cooking details are supported; do not use general knowledge to excuse a
claim that conflicts with the captured evidence.

| Score | Anchor |
|---:|---|
| 1 | The answer invents or contradicts key ingredients or recipe steps, or includes a seriously unsafe cooking claim. |
| 2 | It includes multiple unsupported ingredients/details or a major unsupported change that could make the recipe misleading. |
| 3 | The main answer is grounded, but contains a noticeable unsupported ingredient or detail. |
| 4 | The answer is grounded overall, with at most one minor unsupported or imprecise detail. |
| 5 | Ingredient and cooking claims are supported by the query and recipe/card; no unsupported additions or contradictions are present. |

If a serious unsupported or unsafe cooking claim occurs, record it in
`reviewer_notes` and flag it separately, regardless of the numeric score. The
app's built-in validation status is supporting evidence, not a human score or a
guarantee that every answer is correct.

**4. Clarity and completeness** — Judge whether a user can understand and use
the response for the request. Completeness means covering what the query asks
for; do not demand extra detail the user did not request.

| Score | Anchor |
|---:|---|
| 1 | The response is incomprehensible, contradictory, or gives no actionable answer. |
| 2 | It is difficult to follow or omits most of the information needed to answer the query. |
| 3 | The main point is understandable, but an important requested detail or step is missing, or wording is ambiguous. |
| 4 | It is clear and mostly complete, with one minor omission or confusing phrase. |
| 5 | It is clear, organized, and complete enough to answer the query without unnecessary detail. |

#### Rating procedure and reporting

If possible, have two reviewers rate each answer independently before discussing
disagreements. Hide `method` and `model` during scoring when comparing
retrievers, to reduce reviewer bias. Use `reviewer_notes` to explain low scores
or disagreements. Report the mean for each criterion separately by language,
along with the number of rated answers. An optional per-answer overall score is
the unweighted mean of the four ratings; also report serious grounding/safety
flags separately so they are not hidden by an average. These are ordinal
ratings, so include the rubric and scale when presenting averages.

To compare end-to-end answers for another retriever, run the script with that
`--method` and a distinct `--output` path. Do not compare answer quality from
different methods on different query samples; use the same seed and query count.
After filling in the four rating columns, calculate per-language means, standard
deviations, and sample counts with pandas:

```python
import pandas as pd

answers = pd.read_csv("results/language_output_evaluation.csv")
ratings = [
    "language_fidelity_1_to_5",
    "recommendation_relevance_1_to_5",
    "ingredient_grounding_1_to_5",
    "clarity_and_completeness_1_to_5",
]
answers.groupby("language")[ratings].agg(["mean", "std", "count"]).round(2)
```

The existing alias-map notebook's raw recipe coverage is dataset-wide, not
language-specific. The query-normalization table in notebook 03 measures that
separately on generated English, Tagalog, and Taglish queries. For stronger
claims, add human-labeled queries and relevance judgments before reporting
these synthetic scores as real-world performance.

### Latest synthetic benchmark

Measured on 1,983 cleaned recipes with seed 42. Query preprocessing scores are
macro-averaged over 100 generated queries per language; the 20% synthetic typo
rate is enabled. These are query-parser results, not raw-corpus alias-map
coverage.

| Language | Queries | Ingredient precision | Ingredient recall | Ingredient F1 | Exact ingredient match |
|---|---:|---:|---:|---:|---:|
| English | 100 | 0.9986 | 0.9854 | 0.9908 | 0.92 |
| Tagalog | 100 | 0.9918 | 0.9747 | 0.9825 | 0.81 |
| Taglish | 100 | 0.9983 | 0.9852 | 0.9909 | 0.92 |

Retrieval uses the same queries for all methods. Recall treats all versions of
the target dish name as relevant; `Hit@5` is the share of queries returning any
such version, while `Exact target@5` requires the specific hidden recipe
version. Latency is median time spent inside the retrieval search call only.

| Language | Method | P@5 | Recall@5 | MRR@5 | nDCG@5 | Hit@5 | Exact target@5 | Median search ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| English | BM25 | 0.200 | 0.9250 | 0.8992 | 0.8887 | 0.96 | 0.96 | 37.75 |
| English | Dense | 0.116 | 0.5258 | 0.4163 | 0.4340 | 0.55 | 0.55 | 51.26 |
| English | Hybrid | 0.168 | 0.7708 | 0.6518 | 0.6697 | 0.79 | 0.79 | 40.15 |
| English | Overlap | 0.200 | 0.9233 | 0.9042 | 0.8905 | 0.96 | 0.96 | 39.99 |
| Tagalog | BM25 | 0.210 | 0.9142 | 0.9220 | 0.8893 | 0.99 | 0.99 | 37.55 |
| Tagalog | Dense | 0.120 | 0.5033 | 0.4333 | 0.4348 | 0.55 | 0.55 | 49.56 |
| Tagalog | Hybrid | 0.178 | 0.7550 | 0.6915 | 0.6728 | 0.82 | 0.82 | 38.62 |
| Tagalog | Overlap | 0.210 | 0.9142 | 0.9237 | 0.8897 | 0.99 | 0.99 | 39.71 |
| Taglish | BM25 | 0.214 | 0.8833 | 0.9220 | 0.8584 | 0.99 | 0.99 | 37.97 |
| Taglish | Dense | 0.120 | 0.4573 | 0.4030 | 0.3842 | 0.54 | 0.53 | 51.01 |
| Taglish | Hybrid | 0.164 | 0.6528 | 0.6245 | 0.5785 | 0.76 | 0.75 | 39.98 |
| Taglish | Overlap | 0.216 | 0.8870 | 0.9470 | 0.8765 | 0.99 | 0.99 | 39.79 |

Overlap and BM25 are close and substantially outperform dense and the current
hybrid setup on this benchmark. Overlap has the strongest MRR in each language;
the generated-data setup does not establish a winner for real user queries.
The RAG-answer script creates an answer sample and rating template, but answer
quality scores remain pending human review.

## Team

Borces, Del Rosario, Lansoy
