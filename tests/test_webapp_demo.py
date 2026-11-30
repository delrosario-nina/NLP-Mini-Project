import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "webapp"))

import demo as web_demo  # noqa: E402
from alias_map import alias_map, parents_map  # noqa: E402
from ingredient_utils import build_lookup  # noqa: E402


class WebDemoTests(unittest.TestCase):
    def setUp(self):
        self.lookup, _ = build_lookup(alias_map())
        self.row = pd.Series({
            "recipe_name": "Pork Adobo",
            "canonical_ingredients": ["pork", "soy sauce", "garlic"],
            "canon_list": ["pork", "soy sauce", "garlic"],
            "ingredients": "pork|soy sauce|garlic",
            "instructions": "Prepare pork.|Cook pork with soy sauce.|Serve.",
            "total_time_min": 30.0,
            "cook_time_min": 20.0,
            "servings": 2,
        })
        self.assets = SimpleNamespace(
            df=pd.DataFrame([self.row]),
            lookup=self.lookup,
            parents=parents_map(),
        )

    def test_nonsense_none_tier_has_only_honest_alternative_without_card(self):
        text = web_demo.demo_answer(
            self.assets,
            [(0, 1.0)],
            ["dragonfruit"],
            match_tier="none",
            unmapped=["unicorn"],
            staples={"salt", "water", "cooking oil"},
            lookup=self.lookup,
        )
        self.assertIn("I don't have a recipe that uses unicorn.", text)
        self.assertIn("The closest I can offer is Pork Adobo", text)
        self.assertNotIn("With dragonfruit", text)
        self.assertNotIn("You'll use:", text)
        self.assertNotIn("Steps:", text)
        self.assertEqual(len(text.splitlines()), 2)

    def test_none_tier_adds_a_simple_card_only_for_a_cookable_base(self):
        text = web_demo.demo_answer(
            self.assets,
            [(0, 1.0)],
            ["egg"],
            match_tier="none",
            staples={"salt", "water", "cooking oil"},
            lookup=self.lookup,
        )
        self.assertIn("Simple egg dish", text)
        self.assertIn("You'll use: egg", text)
        self.assertIn("What changed:", text)

    def test_recipe_demo_does_not_append_demo_notice(self):
        text = web_demo.demo_answer(
            self.assets,
            [(0, 1.0)],
            ["pork", "soy sauce"],
            match_tier="partial",
            staples={"salt", "water", "cooking oil"},
            lookup=self.lookup,
        )
        self.assertIn("Heads up — this isn't an exact match.", text)
        self.assertIn("Steps:", text)
        self.assertNotIn("Demo answer generated locally", text)
        self.assertNotIn("No LLM call was made", text)

    def test_unrecognized_followup_does_not_claim_ollama_is_disconnected(self):
        text = web_demo.demo_followup(
            self.assets,
            [(0, 1.0)],
            ["chicken", "string beans"],
            "so ung sitaw ko wala na?",
        )
        self.assertIn("common follow-ups", text)
        self.assertNotIn("Ollama isn't connected", text)
        self.assertNotIn("Start Ollama", text)


if __name__ == "__main__":
    unittest.main()
