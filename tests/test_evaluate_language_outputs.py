import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from evaluate_language_outputs import load_completed_queries


class TestLoadCompletedQueries(unittest.TestCase):
    def test_only_completed_rows_for_the_selected_method_are_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "answers.csv"
            with output.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=("language", "query", "method", "answer"),
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "language": "English",
                        "query": "I have chicken",
                        "method": "hybrid",
                        "answer": "Make chicken adobo.",
                    },
                    {
                        "language": "Tagalog",
                        "query": "May manok ako",
                        "method": "hybrid",
                        "answer": "",
                    },
                    {
                        "language": "Taglish",
                        "query": "May pork ako",
                        "method": "bm25",
                        "answer": "Try pork adobo.",
                    },
                ])

            completed = load_completed_queries(output, "hybrid")

        self.assertEqual(completed, {("English", "I have chicken")})


if __name__ == "__main__":
    unittest.main()
