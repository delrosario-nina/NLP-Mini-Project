"""Capture production RAG answers for a human-rated language evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
WEBAPP = ROOT / "webapp"
for path in (SRC, WEBAPP):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fastapi.testclient import TestClient

import retrieval
from app import app
from retrieval_evaluation import generate_synthetic_queries


RATING_FIELDS = (
    "language_fidelity_1_to_5",
    "recommendation_relevance_1_to_5",
    "ingredient_grounding_1_to_5",
    "clarity_and_completeness_1_to_5",
    "reviewer_notes",
)


def parse_events(response_text: str) -> list[tuple[str, dict]]:
    events = []
    current_event = None
    for line in response_text.splitlines():
        if line.startswith("event: "):
            current_event = line[7:]
        elif line.startswith("data: ") and current_event:
            events.append((current_event, json.loads(line[6:])))
            current_event = None
    return events


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def load_completed_queries(output: Path, method: str) -> set[tuple[str, str]]:
    completed = set()
    with output.open("r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        required = {"language", "query", "method", "answer"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(
                f"Cannot resume {output}: expected columns "
                + ", ".join(sorted(required))
            )
        for row in reader:
            if row.get("method") == method and row.get("answer", "").strip():
                completed.add((row["language"], row["query"]))
    return completed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--queries-per-language",
        type=positive_int,
        default=10,
        help="number of generated prompts per language (default: 10)",
    )
    parser.add_argument(
        "--max-visible-ingredients",
        type=positive_int,
        default=6,
        help="cap pantry ingredients per generated prompt (default: 6)",
    )
    parser.add_argument(
        "--method",
        choices=sorted(retrieval.METHODS),
        default="hybrid",
        help="retrieval method used by the production chat endpoint",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed for reproducible query generation (default: 42)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "language_output_evaluation.csv",
        help="CSV destination for answers and blank human-rating columns",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="allow replacing an existing output CSV",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="append to an existing CSV and skip completed queries",
    )
    args = parser.parse_args()
    if args.overwrite and args.resume:
        parser.error("--overwrite and --resume cannot be used together")
    if args.output.exists() and not (args.overwrite or args.resume):
        raise FileExistsError(
            f"{args.output} already exists; choose another --output path "
            "or pass --overwrite or --resume"
        )

    fields = [
        "language",
        "query",
        "target_recipe",
        "recommended_recipe",
        "method",
        "model",
        "provider",
        "provider_fallback",
        "match_quality",
        "validation",
        "response_time_ms",
        "normalized_ingredients",
        "unmapped_terms",
        "answer",
        *RATING_FIELDS,
    ]
    with TestClient(app) as client:
        assets = app.state.assets
        if assets is None:
            raise RuntimeError(
                "Recipe assets could not be loaded: "
                f"{app.state.error or 'unknown asset-loading error'}"
            )
        queries = generate_synthetic_queries(
            assets,
            max_queries=args.queries_per_language * 3,
            seed=args.seed,
            max_visible_ingredients=args.max_visible_ingredients,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        completed = set()
        if args.resume and args.output.exists():
            completed = load_completed_queries(args.output, args.method)

        mode = "a" if args.resume and args.output.exists() else "w"
        encoding = "utf-8" if mode == "a" else "utf-8-sig"
        failures = []
        succeeded = 0
        with args.output.open(mode, newline="", encoding=encoding) as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if mode == "w":
                writer.writeheader()
            index = 0
            for item in queries:
                query_key = (item["language"], item["query"])
                if query_key in completed:
                    print(
                        f"Skipping completed {item['language']} query.",
                        flush=True,
                    )
                    continue
                index += 1
                print(
                    f"[{index}] Generating {item['language']} answer...",
                    flush=True,
                )
                started = time.perf_counter()
                response = client.post(
                    "/api/chat",
                    json={
                        "pantry": item["query"],
                        "messages": [{"role": "user", "content": item["query"]}],
                        "method": args.method,
                        "k": 3,
                    },
                )
                response_time_ms = (time.perf_counter() - started) * 1000
                response.raise_for_status()
                events = parse_events(response.text)
                errors = [
                    data["message"]
                    for event, data in events
                    if event == "error"
                ]
                if errors:
                    message = "; ".join(errors)
                    failures.append((item["language"], item["query"], message))
                    print(
                        f"[{index}] Failed {item['language']}: {message}",
                        flush=True,
                    )
                    continue

                if not any(event == "meta" for event, _ in events):
                    message = "Chat returned no metadata"
                    failures.append((item["language"], item["query"], message))
                    print(f"[{index}] Failed {item['language']}: {message}", flush=True)
                    continue
                meta = next(
                    (data for event, data in events if event == "meta"),
                    {},
                )
                done = next(
                    (data for event, data in events if event == "done"),
                    {},
                )
                if not done.get("ok"):
                    message = "Chat did not complete successfully"
                    failures.append((item["language"], item["query"], message))
                    print(f"[{index}] Failed {item['language']}: {message}", flush=True)
                    continue
                answer = "".join(
                    data.get("text", "")
                    for event, data in events
                    if event == "token"
                )
                if not answer.strip():
                    message = "Chat returned an empty answer"
                    failures.append((item["language"], item["query"], message))
                    print(f"[{index}] Failed {item['language']}: {message}", flush=True)
                    continue
                recommendations = meta.get("recipes", [])
                writer.writerow({
                    "language": item["language"],
                    "query": item["query"],
                    "target_recipe": item["target_name"],
                    "recommended_recipe": (
                        recommendations[0].get("name", "")
                        if recommendations
                        else ""
                    ),
                    "method": args.method,
                    "model": done.get("model") or meta.get("model") or "",
                    "provider": meta.get("provider", ""),
                    "provider_fallback": done.get("provider_fallback", ""),
                    "match_quality": meta.get("match_quality", ""),
                    "validation": done.get("validation", ""),
                    "response_time_ms": round(response_time_ms, 2),
                    "normalized_ingredients": json.dumps(
                        meta.get("normalized", []),
                        ensure_ascii=False,
                    ),
                    "unmapped_terms": json.dumps(
                        meta.get("unmapped", []),
                        ensure_ascii=False,
                    ),
                    "answer": answer,
                    **{field: "" for field in RATING_FIELDS},
                })
                file.flush()
                succeeded += 1
                print(
                    f"[{index}] Completed "
                    f"{item['language']} in {response_time_ms / 1000:.1f}s",
                    flush=True,
                )

    print(
        f"Completed {succeeded} new queries; "
        f"{len(completed)} already present. Results: {args.output}"
    )
    if failures:
        print(f"{len(failures)} query/queries failed:", file=sys.stderr)
        for language, query, message in failures:
            print(f"- {language}: {query!r}: {message}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
