import sys
import unittest
import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from alias_map import alias_map, parents_map  # noqa: E402
from ingredient_utils import build_lookup, normalize_text  # noqa: E402
from pantry_adapt import (  # noqa: E402
    build_adapted_card,
    build_simple_pantry_card,
    cookability_tier,
    detect_strict,
    get_staples,
    rank_cookability,
    validate_adapted_output,
)
from query_understanding import classify_match  # noqa: E402


def _row(name, ingredients, instructions="Mix.|Cook.|Serve.") -> pd.Series:
    return pd.Series({
        "recipe_name": name,
        "canonical_ingredients": ingredients,
        "canon_list": ingredients,
        "ingredients": "|".join(ingredients),
        "instructions": instructions,
    })


class PantryAdaptTests(unittest.TestCase):
    def setUp(self):
        self.lookup, _ = build_lookup(alias_map())
        self.parents = parents_map()

    def test_default_staples_are_canonical_and_optional(self):
        staples = get_staples()
        self.assertEqual(staples, {"salt", "water", "cooking oil"})
        self.assertIn("black pepper", get_staples(include_pepper=True))
        self.assertIn("sugar", get_staples(include_sugar=True))

    def test_allergen_overrides_staple(self):
        staples = get_staples(include_pepper=True, allergens=["salt"])
        self.assertNotIn("salt", staples)

    def test_strict_phrases_detected_without_disturbing_match_quality(self):
        for text in ("only have toyo and baboy", "yun lang ang toyo", "ito lang: itlog"):
            self.assertTrue(detect_strict(text))
        self.assertFalse(detect_strict("I have pork and might add more"))

    def test_tiers_core_minor_and_no_missing(self):
        ready = _row("Egg Rice", ["egg", "rice", "salt"])
        minor = _row("Ginisang Egg", ["egg", "garlic", "long green pepper"])
        core = _row("Adobong Baboy", ["pork", "soy sauce", "garlic"])
        staples = get_staples()
        self.assertEqual(cookability_tier(ready, ["egg", "rice"], staples=staples), 1)
        self.assertEqual(cookability_tier(minor, ["egg"], staples=staples), 2)
        self.assertEqual(cookability_tier(core, ["egg"], staples=staples), 3)

    def test_rank_prefers_tier_then_existing_pantry_fit_order(self):
        tier1 = _row("Egg Rice", ["egg", "rice"])
        tier2 = _row("Egg Vegetable", ["egg", "garlic"])
        tier3 = _row("Pork Adobo", ["pork", "soy sauce"])
        ranked = rank_cookability(
            [(tier3, 1.0), (tier2, 0.9), (tier1, 0.8)],
            ["egg", "rice"],
            staples=get_staples(),
        )
        self.assertEqual(
            [item["cookability_tier"] for item in ranked],
            [1, 2, 3],
        )

    def test_strict_all_tier3_returns_heavily_adapted_fallback(self):
        row = _row("Pork Adobo", ["pork", "soy sauce", "garlic"])
        ranked = rank_cookability([row], ["egg"], strict=True, staples=get_staples())
        self.assertEqual(len(ranked), 1)
        self.assertEqual(ranked[0]["cookability_tier"], 3)
        card = build_adapted_card(row, ["egg"], staples=get_staples(), strict=True)
        self.assertIn("Heavily adapted", card["adaptation_note"])

    def test_toyo_and_baboy_card_uses_staples_and_drops_nothing_core(self):
        pantry, _ = normalize_text("baboy at toyo", self.lookup)
        row = _row(
            "Fried Pork Adobo",
            ["pork", "soy sauce", "vinegar", "garlic"],
            "Marinate pork with soy sauce and vinegar.|Simmer pork.|Serve.",
        )
        card = build_adapted_card(
            row, pantry, lookup=self.lookup, staples=get_staples()
        )
        self.assertIn("pork", card["usable_ingredients"])
        self.assertIn("soy sauce", card["usable_ingredients"])
        self.assertEqual(card["cookability_tier"], 2)
        self.assertNotIn("buy", card["adaptation_note"].lower())
        self.assertEqual(card["adapted_name"], "Soy-braised pork")
        self.assertGreaterEqual(len(card["steps"]), 3)
        self.assertLessEqual(len(card["steps"]), 6)
        step_mentions = {
            item
            for step in card["steps"]
            for item in normalize_text(step, self.lookup)[0]
        }
        self.assertIn("soy sauce", step_mentions)
        self.assertTrue(any("soy sauce" in step for step in card["steps"]))
        self.assertIn("soy sauce", card["adaptation_note"])
        self.assertLessEqual(step_mentions, set(pantry) | get_staples())

    def test_upgrades_are_omitted_when_empty_and_only_list_missing_non_staples(self):
        complete = _row(
            "Egg",
            ["egg", "salt", "cooking oil"],
            "Cook the egg in oil.|Serve.",
        )
        card = build_adapted_card(
            complete, ["egg"], lookup=self.lookup, staples=get_staples()
        )
        self.assertEqual(card["upgrade_ingredients"], [])

        adapted = _row(
            "Pork Adobo",
            ["pork", "soy sauce", "vinegar", "garlic", "salt"],
            "Cook pork with soy sauce.|Serve.",
        )
        card = build_adapted_card(
            adapted, ["pork", "soy sauce"], lookup=self.lookup, staples=get_staples()
        )
        self.assertTrue(card["upgrade_ingredients"])
        self.assertNotIn("salt", card["upgrade_ingredients"])
        self.assertFalse(
            set(card["upgrade_ingredients"]) & set(get_staples())
        )

    def test_generic_code_step_is_trusted_for_coverage_validation(self):
        row = _row(
            "Pork Adobo",
            ["pork", "soy sauce"],
            "Prepare pork.|Cook pork.|Serve.",
        )
        card = build_adapted_card(
            row, ["pork", "soy sauce"], lookup=self.lookup, staples=get_staples()
        )
        self.assertTrue(card["trusted_step_indexes"])
        passed, violations = validate_adapted_output(
            "Steps:\n1. Prepare pork.\n2. Cook pork.\n3. Serve.\n"
            "What changed: this is soy-braised pork rather than classic Pork Adobo.",
            card,
            ["pork", "soy sauce"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertTrue(passed, violations)

    def test_generic_pork_covers_recipe_pork_belly_without_claiming_a_missing_cut(self):
        row = _row(
            "Pork Adobo",
            ["pork_belly", "soy sauce"],
            "Prepare pork belly.|Cook pork belly with soy sauce.|Serve.",
        )
        card = build_adapted_card(
            row,
            ["pork", "soy sauce"],
            lookup=self.lookup,
            staples=get_staples(),
            parents=self.parents,
        )
        self.assertIn("pork", card["usable_ingredients"])
        self.assertNotIn("pork belly", card["dropped_ingredients"])
        self.assertEqual(card["cookability_tier"], 1)
        ranked = rank_cookability(
            [row],
            ["pork", "soy sauce"],
            staples=get_staples(),
            parents=self.parents,
        )
        self.assertEqual(ranked[0]["cookability_tier"], 1)

    def test_simple_none_tier_card_requires_a_recognized_cookable_base(self):
        self.assertIsNotNone(build_simple_pantry_card(["egg"], staples=get_staples()))
        self.assertIsNone(
            build_simple_pantry_card(
                ["dragonfruit"], staples=get_staples()
            )
        )

    def test_unsupported_ingredient_coverage_marks_tier_three_for_simple_fallback(self):
        row = _row("Rice Dish", ["rice"], "Mix.|Cook.|Serve.")
        card = build_adapted_card(
            row, ["rice"], lookup=self.lookup, staples=get_staples()
        )
        self.assertEqual(card["cookability_tier"], 3)
        self.assertIn("rice", card["unsupported_steps"])

    def test_one_egg_card_is_simple_and_condiment_only_can_be_tiered(self):
        egg = _row("Scrambled Egg", ["egg", "salt", "cooking oil"])
        card = build_adapted_card(egg, ["egg"], lookup=self.lookup, staples=get_staples())
        self.assertEqual(card["cookability_tier"], 1)
        condiment = _row("Soy Garlic Egg", ["soy sauce", "garlic", "egg"])
        card = build_adapted_card(condiment, ["soy sauce", "garlic"], lookup=self.lookup, staples=get_staples())
        self.assertGreaterEqual(card["cookability_tier"], 1)

    def test_owned_substitute_rule_excludes_missing_or_unowned_items(self):
        row = _row("Calamansi Chicken", ["chicken", "calamansi"])
        card = build_adapted_card(row, ["chicken", "lemon"], lookup=self.lookup, staples=get_staples())
        self.assertEqual(card["pantry_substitutes"], [{"missing": "calamansi", "replacement": "lemon"}])
        card = build_adapted_card(row, ["chicken"], lookup=self.lookup, staples=get_staples())
        self.assertEqual(card["pantry_substitutes"], [])

    def test_validator_catches_injected_ingredient(self):
        row = _row("Egg Rice", ["egg", "rice"])
        card = build_adapted_card(row, ["egg"], lookup=self.lookup, staples=get_staples())
        passed, violations = validate_adapted_output(
            "Add shrimp and serve.",
            card,
            ["egg"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertFalse(passed)
        self.assertIn("shrimp", violations)

    def test_validator_ignores_optional_upgrade_and_none_opening(self):
        row = _row("Pork Adobo", ["pork", "soy sauce"])
        card = build_adapted_card(row, ["egg"], lookup=self.lookup, staples=get_staples())
        text = (
            "I don't have a recipe that uses unicorn, dragonfruit. "
            "The closest thing I can suggest is 'Pork Adobo'.\n"
            "Optional upgrade: add shrimp next time."
        )
        passed, violations = validate_adapted_output(
            text, card, ["egg"], staples=get_staples(), lookup=self.lookup
        )
        self.assertTrue(passed)
        self.assertEqual(violations, [])

    def test_nonsense_tags_and_empty_match_edge_cases_are_not_adapted(self):
        row = _row("Pork Adobo", ["pork", "soy sauce"])
        card = build_adapted_card(row, ["dragonfruit", "unicorn"], lookup=self.lookup, staples=get_staples())
        self.assertIn("pork", card["dropped_ingredients"])
        self.assertEqual(card["cookability_tier"], 3)
        self.assertEqual(rank_cookability([], ["egg"], strict=True), [])

    def test_match_quality_and_cookability_are_separate(self):
        row = _row("Pork Adobo", ["pork", "soy sauce", "vinegar", "garlic"])
        self.assertEqual(classify_match(row, ["garlic"]), "partial")
        card = build_adapted_card(
            row,
            ["garlic"],
            lookup=self.lookup,
            staples=get_staples(),
        )
        self.assertEqual(card["cookability_tier"], 3)
        self.assertEqual(classify_match(row, ["pork", "soy sauce"]), "match")

    def test_none_match_does_not_adapt_recipe_as_a_match(self):
        row = _row("Pork Adobo", ["pork", "soy sauce", "garlic"])
        self.assertEqual(classify_match(row, ["dragonfruit"]), "none")
        card = build_adapted_card(
            row,
            ["dragonfruit"],
            lookup=self.lookup,
            staples=get_staples(),
        )
        self.assertIn("pork", card["dropped_ingredients"])

    def test_mock_ollama_can_inject_and_test_validation(self):
        mock_path = ROOT / "webapp" / "tools" / "mock_ollama.py"
        spec = importlib.util.spec_from_file_location("mock_ollama", mock_path)
        mock = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mock)
        bad = mock.answer_for({
            "messages": [{
                "role": "user",
                "content": "Dish name: Egg Rice\nRETURN_BAD_INGREDIENT",
            }]
        })
        self.assertIn("shrimp", bad)
        self.assertEqual(mock.scenario_status("unauthorized"), 401)
        self.assertEqual(mock.scenario_status("rate_limit"), 429)
        self.assertIsNone(mock.scenario_status("timeout"))
        self.assertEqual(mock.scenario_status("bad"), 200)


if __name__ == "__main__":
    unittest.main()
