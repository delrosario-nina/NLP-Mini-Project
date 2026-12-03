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
    _adapted_steps,
    build_adapted_card,
    cookability_tier,
    detect_strict,
    get_staples,
    rank_cookability,
    trim_reference_sentence,
    validate_adapted_output,
)
from query_understanding import classify_match  # noqa: E402


def _row(name, ingredients, instructions="Mix.|Cook.|Serve.") -> pd.Series:
    return pd.Series({
        "recipe_id": 123,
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

    def test_unmapped_raw_core_ingredient_prevents_tier_one_and_tikoy_is_not_egg(self):
        tikoy = pd.Series({
            "recipe_id": 1015,
            "recipe_name": "Tikoy",
            "canonical_ingredients": ["egg", "cooking oil"],
            "canon_list": ["egg", "cooking oil"],
            "ingredients": "2 large eggs | 1 sliced tikoy | oil",
            "ingredient_lines": [
                "2 large eggs (beaten)",
                "1 6-inch tikoy (sliced 1-cm thick)",
                "Oil (for frying)",
            ],
            "instructions": "Beat the eggs. Coat and fry the tikoy in oil.",
        })
        self.assertEqual(
            cookability_tier(
                tikoy, ["egg"], staples=get_staples(), lookup=self.lookup
            ),
            3,
        )
        card = build_adapted_card(
            tikoy, ["egg"], lookup=self.lookup, staples=get_staples()
        )
        self.assertIn("tikoy", card["unknown_core_ingredients"])
        self.assertIn("tikoy", card["dropped_ingredients"])
        self.assertEqual(card["steps"], [])
        self.assertTrue(card["adapted_name"].startswith("Adapted "))

        egg = _row(
            "Simple Egg",
            ["egg", "cooking oil"],
            "Beat egg. Fry the egg in oil.",
        )
        ranked = rank_cookability(
            [tikoy, egg],
            ["egg"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertEqual(ranked[0]["row"]["recipe_name"], "Simple Egg")

    def test_raw_preparation_descriptors_do_not_create_unknown_core_ingredients(self):
        potato_omelet = pd.Series({
            "recipe_id": 1366,
            "recipe_name": "Potato Omelet",
            "canonical_ingredients": ["potato", "egg", "salt"],
            "ingredient_lines": [
                "1 medium potato (washed and scrubbed)",
                "Salt (to season)",
                "2 eggs",
            ],
        })
        self.assertEqual(
            cookability_tier(
                potato_omelet,
                ["potato", "egg"],
                staples=get_staples(),
                lookup=self.lookup,
            ),
            1,
        )

    def test_raw_canonical_missing_from_cleaned_list_is_unknown_core(self):
        incomplete = pd.Series({
            "recipe_id": 884,
            "recipe_name": "Tofu with Tausi",
            "canonical_ingredients": ["tofu"],
            "ingredient_lines": ["1 can salted black beans (tausi)", "1 package firm tofu"],
            "instructions": "Add tausi. Cook the tofu.",
        })
        card = build_adapted_card(
            incomplete, ["tofu"], lookup=self.lookup, staples=get_staples()
        )
        self.assertIn("tausi", card["unknown_core_ingredients"])
        self.assertEqual(card["cookability_tier"], 3)
        self.assertTrue(card["adapted_name"].startswith("Adapted "))
        self.assertNotIn("Add tausi.", [step["text"] for step in card["steps"]])

        stale_lookup, _ = build_lookup({"tofu": ["tofu"]})
        stale_alias = pd.Series({
            "recipe_id": 885,
            "recipe_name": "Tofu with Black Beans",
            "canonical_ingredients": ["tofu"],
            "ingredient_lines": ["1 can salted black beans (tausi)", "firm tofu"],
            "instructions": "Add tausi. Cook the tofu.",
        })
        stale_card = build_adapted_card(
            stale_alias, ["tofu"], lookup=stale_lookup, staples=get_staples()
        )
        self.assertIn("tausi", stale_card["unknown_core_ingredients"])
        self.assertNotIn("Add tausi.", [step["text"] for step in stale_card["steps"]])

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

    def test_grounding_rank_prefers_user_ingredients_used_in_source_steps(self):
        weak = _row(
            "Tofu Sisig",
            ["tofu", "salt", "black pepper", "garlic"],
            "Cook tofu in oil.|Serve.",
        )
        grounded = _row(
            "Salt And Pepper Tofu",
            ["tofu", "salt", "black pepper", "garlic"],
            "Season tofu with salt and black pepper.|Fry tofu in oil.",
        )
        ranked = rank_cookability(
            [weak, grounded],
            ["tofu", "salt", "black pepper"],
            staples=get_staples(include_pepper=True),
            lookup=self.lookup,
            user_ingredients=["tofu", "salt", "black pepper"],
        )
        self.assertEqual(ranked[0]["row"]["recipe_name"], "Salt And Pepper Tofu")
        self.assertEqual(ranked[0]["grounding_coverage"], 3)
        self.assertEqual(ranked[1]["grounding_coverage"], 1)
        self.assertEqual(ranked[0]["adapted_card"]["not_used_ingredients"], [])
        self.assertIn(
            "black pepper", ranked[0]["adapted_card"]["usable_ingredients"]
        )
        self.assertIn(
            "cooking oil", ranked[0]["adapted_card"]["usable_ingredients"]
        )
        unused = build_adapted_card(
            grounded,
            ["tofu", "salt", "black pepper", "sugar"],
            lookup=self.lookup,
            staples=get_staples(include_pepper=True),
            user_ingredients=["tofu", "salt", "black pepper", "sugar"],
        )
        self.assertEqual(unused["not_used_ingredients"], ["sugar"])
        self.assertNotIn("sugar", unused["usable_ingredients"])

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
        self.assertTrue(card["steps"])
        self.assertTrue(all(step["source_recipe_id"] == 123 for step in card["steps"]))
        step_mentions = {
            item
            for step in card["steps"]
            for item in normalize_text(step["text"], self.lookup)[0]
        }
        self.assertIn("soy sauce", step_mentions)
        self.assertTrue(any("soy sauce" in step["text"] for step in card["steps"]))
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

    def test_source_backed_steps_include_recipe_and_sentence_provenance(self):
        row = _row(
            "Pork Adobo",
            ["pork", "soy sauce"],
            "Prepare pork.|Cook pork with soy sauce.|Serve.",
        )
        card = build_adapted_card(
            row, ["pork", "soy sauce"], lookup=self.lookup, staples=get_staples()
        )
        self.assertTrue(card["steps"])
        self.assertTrue(
            all(
                step["source_recipe_id"] == 123
                and isinstance(step["source_sentence_index"], int)
                for step in card["steps"]
            )
        )
        passed, violations = validate_adapted_output(
            "Steps:\n1. Prepare pork.\n2. Cook pork with soy sauce.\n3. Serve.\n"
            "What changed: this is soy-braised pork rather than classic Pork Adobo.",
            card,
            ["pork", "soy sauce"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertTrue(passed, violations)

    def test_validator_rejects_steps_without_provenance(self):
        row = _row(
            "Pork",
            ["pork"],
            "Cook pork in oil.",
        )
        card = build_adapted_card(
            row, ["pork"], lookup=self.lookup, staples=get_staples()
        )
        card["steps"][0]["source_recipe_id"] = None
        passed, violations = validate_adapted_output(
            "Steps:\n1. Cook pork in oil.",
            card,
            ["pork"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertFalse(passed)
        self.assertIn("step 1 has no source provenance", violations)

    def test_validator_rejects_cooking_actions_not_in_source_sentence(self):
        row = _row("Pork", ["pork"], "Cook pork in oil.")
        card = build_adapted_card(
            row, ["pork"], lookup=self.lookup, staples=get_staples()
        )
        passed, violations = validate_adapted_output(
            "Steps:\n1. Fry pork in oil.",
            card,
            ["pork"],
            staples=get_staples(),
            lookup=self.lookup,
        )
        self.assertFalse(passed)
        self.assertTrue(any("unsupported cooking action" in item for item in violations))

    def test_no_source_cooking_sentence_means_no_synthetic_steps(self):
        row = _row(
            "Bangus Belly Bistek",
            ["milkfish", "tomato", "cooking oil", "garlic"],
            "Cook garlic with oil.|Serve.",
        )
        pantry = ["milkfish", "tomato"]
        card = build_adapted_card(
            row, pantry, lookup=self.lookup, staples=get_staples()
        )

        self.assertEqual(card["steps"], [])
        self.assertFalse(card["has_main_cooking_step"])
        self.assertIn("no source-backed cooking sentence", card["adaptation_note"])
        self.assertNotIn("Prepare the milkfish", card["adaptation_note"])

    def test_sentence_trimming_preserves_available_bangus_method_sentences(self):
        instructions = (
            "Heat oil and saute garlic until golden brown. "
            "Add onion and cook until translucent. "
            "Add tomatoes and cook until mushy. "
            "Add soy-calamansi mixture. "
            "Add milkfish bellies, one at a time. "
            "Add water. Boil and cover for 2 minutes. "
            "Add pepper. Reduce and simmer until bellies are cooked firm."
        )
        steps, _ = _adapted_steps(
            instructions,
            ["cooking oil", "milkfish", "soy sauce", "tomato", "water"],
            set(get_staples()),
            self.lookup,
            self.parents,
            123,
        )
        texts = [step["text"] for step in steps]
        self.assertIn("Heat oil.", texts)
        self.assertIn("Add tomatoes and cook until mushy.", texts)
        self.assertIn("Add milkfish bellies, one at a time.", texts)
        self.assertIn("Add water.", texts)
        self.assertIn("Boil and cover for 2 minutes.", texts)
        self.assertIn("Reduce and simmer until bellies are cooked firm.", texts)
        self.assertNotIn("Add onion and cook until translucent.", texts)
        self.assertNotIn("Heat oil and saute garlic until golden brown.", texts)

    def test_sentence_trimming_keeps_available_pork_and_sauce_phrases(self):
        instructions = (
            "Place pork and garlic in a wok. "
            "Season with salt and pepper. "
            "Add water, vinegar, and soy sauce. "
            "Simmer over low heat until pork is tender and liquid is reduced by half."
        )
        steps, _ = _adapted_steps(
            instructions,
            ["pork", "soy sauce", "salt", "water"],
            set(get_staples()),
            self.lookup,
            self.parents,
            123,
        )
        texts = [step["text"] for step in steps]
        self.assertIn("Place pork in a wok.", texts)
        self.assertIn("Season with salt.", texts)
        self.assertIn("Add water and soy sauce.", texts)
        self.assertIn(
            "Simmer over low heat until pork is tender and liquid is reduced by half.",
            texts,
        )

    def test_sentence_trimming_removes_unavailable_item_quantity_and_modifier(self):
        trimmed = trim_reference_sentence(
            "Combine soy sauce, 1/4 cup water, sugar, and minced garlic.",
            ["soy sauce", "sugar"],
            self.lookup,
            self.parents,
        )
        self.assertEqual(trimmed, "Combine soy sauce, sugar.")
        mixed = trim_reference_sentence(
            "Combine soy sauce, calamansi juice, minced garlic, and sugar if using "
            "(Sa malaking mangkok, paghaluin ang toyo, kalamansi, bawang at asukal).",
            ["soy sauce"],
            self.lookup,
            self.parents,
        )
        self.assertEqual(mixed, "Combine soy sauce.")
        served = trim_reference_sentence(
            "Serve with rice and sliced tomatoes.",
            ["tomato"],
            self.lookup,
            self.parents,
        )
        self.assertEqual(served, "Serve with sliced tomatoes.")
        brine = trim_reference_sentence(
            "In a pot, combine pork belly, water, vinegar, and salt.",
            ["water", "salt"],
            self.lookup,
            self.parents,
        )
        self.assertEqual(brine, "In a pot, combine water and salt.")
        self.assertIsNone(
            trim_reference_sentence(
                "Add garlic and season with salt.",
                ["salt"],
                self.lookup,
                self.parents,
            )
        )

    def test_sentence_trimming_keeps_seasoning_after_unavailable_protein(self):
        trimmed = trim_reference_sentence(
            "Add in ground pork and season with salt and pepper.",
            {"salt", "black pepper"},
            self.lookup,
            self.parents,
        )
        self.assertEqual(trimmed, "Season with salt and pepper.")

    def test_sentence_trimming_keeps_water_and_salt_in_tofu_brine(self):
        instructions = (
            "Make brine solution: Mix together hot water, salt and garlic and onion powder. "
            "Stir until ingredients have dissolved. Set aside."
        )
        steps, _ = _adapted_steps(
            instructions,
            ["tofu", "salt", "water"],
            set(get_staples()),
            self.lookup,
            self.parents,
            123,
        )
        retained = " ".join(step["text"] for step in steps).lower()
        self.assertIn("hot water", retained)
        self.assertIn("salt", retained)
        self.assertNotIn("powder", retained)
        self.assertNotIn("garlic", retained)
        self.assertNotIn("onion", retained)

    def test_sentence_trimming_recognizes_soy_calamansi_compound_locally(self):
        steps, _ = _adapted_steps(
            "Add soy-calamansi mixture.",
            ["soy sauce"],
            set(get_staples()),
            self.lookup,
            self.parents,
            123,
        )
        self.assertIn("Add soy mixture.", [step["text"] for step in steps])

    def test_instruction_ingredient_is_usable_even_when_missing_from_canon_list(self):
        bangus = _row(
            "Bangus Belly Bistek",
            ["milkfish", "tomato", "cooking oil", "garlic", "onion"],
            "Heat oil and saute garlic until golden brown. "
            "Add soy-calamansi mixture. Add milkfish bellies. Add tomato. "
            "Add water. Boil and cover for 2 minutes. "
            "Reduce and simmer until bellies are cooked firm.",
        )
        pantry = ["milkfish", "soy sauce", "tomato"]
        card = build_adapted_card(
            bangus,
            pantry,
            lookup=self.lookup,
            staples=get_staples(),
            user_ingredients=pantry,
        )
        self.assertIn("Add soy mixture.", [step["text"] for step in card["steps"]])
        self.assertIn("soy sauce", card["usable_ingredients"])
        self.assertEqual(card["not_used_ingredients"], [])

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

    def test_unsupported_ingredient_coverage_marks_tier_three_for_simple_fallback(self):
        row = _row("Rice Dish", ["rice"], "Mix.|Cook.|Serve.")
        card = build_adapted_card(
            row, ["rice"], lookup=self.lookup, staples=get_staples()
        )
        self.assertEqual(card["cookability_tier"], 3)
        self.assertIn("rice", card["unsupported_steps"])

    def test_one_egg_card_is_simple_and_condiment_only_can_be_tiered(self):
        egg = _row(
            "Scrambled Egg",
            ["egg", "salt", "cooking oil"],
            "Beat the egg.|Cook the egg in oil.|Serve.",
        )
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
