import sys
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "webapp"))

from retrieval_evaluation import (
    evaluate_query_preprocessing,
    generate_synthetic_queries,
)


class TestQueryPreprocessingEvaluation(unittest.TestCase):
    def test_synthetic_queries_can_cap_visible_ingredients(self):
        assets = type("Assets", (), {})()
        assets.lookup = {}
        assets.df = pd.DataFrame([{
            "recipe_id": "recipe-1",
            "recipe_name": "Test Dish",
            "canonical_ingredients": [f"ingredient-{i}" for i in range(12)],
            "is_vegan": False,
            "is_vegetarian": False,
            "total_time_min": None,
        }])

        queries = generate_synthetic_queries(
            assets,
            max_queries=1,
            max_visible_ingredients=6,
            typo_rate=0,
        )

        self.assertLessEqual(len(queries[0]["visible_ingredients"]), 6)
        self.assertGreaterEqual(len(queries[0]["visible_ingredients"]), 1)

        with self.assertRaises(ValueError):
            generate_synthetic_queries(
                assets,
                max_queries=1,
                max_visible_ingredients=0,
            )

    def test_reports_separate_scores_for_each_generated_language(self):
        assets = type("Assets", (), {})()
        assets.lookup = {
            "garlic": "garlic",
            "bawang": "garlic",
            "onion": "onion",
            "sibuyas": "onion",
            "chicken": "chicken",
            "manok": "chicken",
            "pork": "pork",
            "baboy": "pork",
        }
        assets.df = pd.DataFrame([
            {
                "recipe_id": f"recipe-{index}",
                "recipe_name": f"Dish {index}",
                "canonical_ingredients": ingredients,
                "is_vegan": False,
                "is_vegetarian": False,
                "total_time_min": None,
            }
            for index, ingredients in enumerate(
                (["garlic", "onion"], ["chicken", "garlic"], ["pork", "onion"])
            )
        ])

        scores = evaluate_query_preprocessing(
            assets,
            max_queries=3,
            seed=42,
            typo_rate=0,
        )

        self.assertEqual(set(scores["language"]), {"English", "Tagalog", "Taglish"})
        self.assertEqual(scores["query_count"].tolist(), [1, 1, 1])
        self.assertEqual(scores["ingredient_f1"].tolist(), [1, 1, 1])
        self.assertEqual(scores["exact_ingredient_match_rate"].tolist(), [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
