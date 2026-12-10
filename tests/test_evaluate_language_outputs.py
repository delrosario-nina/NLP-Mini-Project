import csv
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from evaluate_language_outputs import OUTPUT_FIELDS, load_completed_queries


class TestLoadCompletedQueries(unittest.TestCase):
    def test_output_has_only_the_requested_columns_in_order(self):
        self.assertEqual(
            OUTPUT_FIELDS,
            (
                "Prompt",
                "Retrieval method",
                "Recipe name retrieved",
                "Normalized ingredients",
                "Unmapped ingredients",
                "Response",
            ),
        )

    def test_only_completed_rows_for_the_selected_method_are_skipped(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "answers.csv"
            with output.open("w", newline="", encoding="utf-8-sig") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=(
                        "Prompt",
                        "Retrieval method",
                        "Recipe name retrieved",
                        "Normalized ingredients",
                        "Unmapped ingredients",
                        "Response",
                    ),
                )
                writer.writeheader()
                writer.writerows([
                    {
                        "Prompt": "I have chicken",
                        "Retrieval method": "hybrid",
                        "Response": "Make chicken adobo.",
                    },
                    {
                        "Prompt": "May manok ako",
                        "Retrieval method": "hybrid",
                        "Response": "",
                    },
                    {
                        "Prompt": "May pork ako",
                        "Retrieval method": "bm25",
                        "Response": "Try pork adobo.",
                    },
                ])

            completed = load_completed_queries(output, "hybrid")

        self.assertEqual(completed, {("hybrid", "I have chicken")})


if __name__ == "__main__":
    unittest.main()
