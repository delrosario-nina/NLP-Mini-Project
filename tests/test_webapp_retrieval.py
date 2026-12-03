import unittest

import numpy as np
import pandas as pd

from webapp import retrieval


class _BM25:
    def get_scores(self, _tokens):
        return np.array([0.0, 0.0, 3.0])


class _Embedder:
    def encode(self, _texts, **_kwargs):
        return np.array([[1.0, 0.0]])


class WebappRetrievalTests(unittest.TestCase):
    def test_query_splits_conjunctions_before_alias_matching(self):
        query = (
            "i only have tofu and salt and pepper and i am vegetarian "
            "and i only have 30 mins time to cook what should i cook?"
        )
        canonicals, corrections, unmapped = retrieval.resolve_query(
            query,
            {"tofu": "tofu", "salt": "salt", "=pepper": "black pepper", "lime": "lime"},
        )
        self.assertEqual(canonicals, ["tofu", "salt", "black pepper"])
        self.assertEqual(corrections, {})
        self.assertEqual(unmapped, [])

    def test_query_stopwords_cover_typos_and_tagalog_cooking_terms(self):
        canonicals, corrections, unmapped = retrieval.resolve_query(
            "bigyan mo ko ng bangus and toyo and sugar kamatis na recip",
            {
                "bangus": "milkfish",
                "toyo": "soy sauce",
                "sugar": "sugar",
                "kamatis": "tomato",
            },
        )
        self.assertEqual(
            canonicals,
            ["milkfish", "soy sauce", "sugar", "tomato"],
        )
        self.assertEqual(corrections, {})
        self.assertEqual(unmapped, [])

    def test_fuzzy_query_resolution_corrects_typo_and_rejects_tied_candidates(self):
        canonicals, corrections, unmapped = retrieval.resolve_query(
            "I only have tofo and am vegetarian", {"tofu": "tofu"}
        )
        self.assertEqual(canonicals, ["tofu"])
        self.assertEqual(corrections, {"tofo": "tofu"})
        self.assertEqual(unmapped, [])

        canonicals, corrections, unmapped = retrieval.resolve_query(
            "tofw", {"tofu": "tofu", "tofv": "tofv"}
        )
        self.assertEqual(canonicals, [])
        self.assertEqual(corrections, {})
        self.assertEqual(unmapped, ["tofw"])

    def test_diet_tags_handle_hidden_animal_terms_and_plant_exceptions(self):
        plant_recipe = pd.Series(
            {
                "recipe_name": "Coconut eggplant curry",
                "ingredient_lines": ["coconut milk", "oyster mushroom", "gulaman"],
                "ingredient_list": ["peanut butter"],
                "canonical_ingredients": ["eggplant"],
            }
        )
        patis_recipe = pd.Series(
            {
                "recipe_name": "Tofu stir-fry",
                "ingredient_lines": ["patis"],
                "ingredient_list": [],
                "canonical_ingredients": ["tofu"],
            }
        )
        self.assertEqual(retrieval._recipe_diet_tags(plant_recipe), (True, True))
        self.assertEqual(retrieval._recipe_diet_tags(patis_recipe), (False, False))

    def test_build_mask_uses_vegetarian_tag_and_total_time(self):
        df = pd.DataFrame(
            {
                "is_vegetarian": [True, False, True],
                "is_vegan": [True, False, False],
                "total_time_min": [20, 10, np.nan],
            }
        )
        self.assertEqual(
            retrieval.mask_positions(retrieval.build_mask(df, "vegetarian", 30)),
            [0],
        )
        self.assertEqual(
            retrieval.mask_positions(
                retrieval.build_mask(df, "vegetarian", 30, keep_unknown_time=True)
            ),
            [0, 2],
        )

    def test_recipe_facts_omit_canonical_pantry_staples(self):
        row = pd.Series(
            {
                "recipe_name": "Tofu garlic",
                "canonical_ingredients": ["tofu", "salt", "cooking oil", "garlic"],
                "total_time_min": 20,
            }
        )
        facts = retrieval.recipe_facts(row, ["tofu"])
        self.assertEqual(facts["missing"], ["garlic"])

    def test_displayed_recipe_steps_keep_source_recipe_and_sentence_ids(self):
        row = pd.Series({
            "recipe_id": 88,
            "instructions": "Add tofu. Cook tofu. Serve.",
        })
        self.assertEqual(
            retrieval._steps(row),
            [
                {
                    "text": "Add tofu.",
                    "source_recipe_id": 88,
                    "source_sentence_index": 0,
                },
                {
                    "text": "Cook tofu.",
                    "source_recipe_id": 88,
                    "source_sentence_index": 1,
                },
                {
                    "text": "Serve.",
                    "source_recipe_id": 88,
                    "source_sentence_index": 2,
                },
            ],
        )

    def test_pantry_ranking_prioritizes_non_staple_matches_before_missing_count(self):
        df = pd.DataFrame(
            {
                "recipe_name": ["Tofu garlic", "Tofu soy garlic", "Homemade Potato Chips"],
                "canonical_ingredients": [
                    ["tofu", "garlic"],
                    ["tofu", "soy sauce", "garlic"],
                    ["potato", "salt", "black pepper", "cooking oil"],
                ],
                "total_time_min": [20, 25, 15],
            }
        )
        assets = retrieval.Assets(
            df=df, lookup={}, parents={}, groups={}, bm25=None,
            embedder=None, vecs=np.empty((3, 0)),
        )
        self.assertEqual(
            retrieval.rank_by_pantry_fit(
                assets,
                [(0, 0.8), (1, 0.1), (2, 0.9)],
                ["tofu", "soy sauce", "salt", "black pepper"],
            ),
            [(1, 0.1), (0, 0.8), (2, 0.9)],
        )

    def test_constraint_merge_handles_tagalog_meat_only_and_time_phrases(self):
        self.assertEqual(retrieval.merge_constraints({}, ["walang karne"])["diet"], "vegetarian")
        for text, expected in (
            ("30 mins", 30),
            ("1 hr", 60),
            ("kalahating oras", 30),
        ):
            with self.subTest(text=text):
                self.assertEqual(
                    retrieval.merge_constraints({}, [text])["max_minutes"], expected
                )

    def test_search_applies_mask_before_ranking_and_drops_bm25_zero_scores(self):
        df = pd.DataFrame(
            {
                "canon_match": [{"tofu"}, {"garlic"}, {"tofu"}],
                "canon_list": [["tofu"], ["garlic"], ["tofu"]],
            }
        )
        assets = retrieval.Assets(
            df=df,
            lookup={"tofu": "tofu"},
            parents={},
            groups={},
            bm25=_BM25(),
            embedder=_Embedder(),
            vecs=np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        )
        hits, _, _ = retrieval.search(
            assets, "tofu", method="bm25", k=3, restrict_positions=[0, 1, 2]
        )
        self.assertEqual([pos for pos, _ in hits], [2])

        hits, _, _ = retrieval.search(
            assets, "tofu", method="overlap", k=3, restrict_positions=[1]
        )
        self.assertEqual(hits, [])


if __name__ == "__main__":
    unittest.main()
