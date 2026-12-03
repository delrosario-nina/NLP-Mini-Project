import os
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "webapp"))

import app as web_app  # noqa: E402
import prompts  # noqa: E402
from alias_map import alias_map  # noqa: E402
from ingredient_utils import build_lookup  # noqa: E402
from pantry_adapt import build_adapted_card, get_staples  # noqa: E402


class WebPromptTests(unittest.TestCase):
    def setUp(self):
        self.lookup, _ = build_lookup(alias_map())
        self.card = build_adapted_card(
            pd.Series({
                "recipe_id": 404,
                "recipe_name": "Pork Adobo",
                "canonical_ingredients": ["pork", "soy sauce", "vinegar"],
                "canon_list": ["pork", "soy sauce", "vinegar"],
                "instructions": "Prepare pork.|Cook pork with soy sauce.|Serve.",
            }),
            ["pork", "soy sauce"],
            lookup=self.lookup,
            staples=get_staples(),
        )

    def test_cloud_config_uses_app_specific_host_and_model_without_leaking_key(self):
        with patch.dict(os.environ, {
            "OLLAMA_API_KEY": "test-secret",
            "LUTONG_LLM_MODEL": "exact-cloud-model",
            "LUTONG_LLM_HOST": "http://not-the-cloud",
        }):
            config = prompts.llm_config()
            self.assertEqual(config["host"], "https://ollama.com")
            self.assertEqual(config["model"], "exact-cloud-model")
            self.assertNotIn("test-secret", prompts.friendly_llm_error(
                RuntimeError("request contains test-secret")
            ))

    def test_generate_sends_bearer_header_and_uses_bounded_timeout(self):
        captured = {}

        class FakeClient:
            def __init__(self, **kwargs):
                captured.update(kwargs)

            def chat(self, **kwargs):
                return iter([{"message": {"content": "ok"}}])

        with patch.dict(os.environ, {
            "OLLAMA_API_KEY": "test-secret",
            "LUTONG_LLM_MODEL": "exact-cloud-model",
        }), patch("ollama.Client", FakeClient):
            self.assertEqual(
                "".join(prompts.generate([{"role": "user", "content": "hi"}])),
                "ok",
            )
        self.assertEqual(captured["host"], "https://ollama.com")
        self.assertEqual(
            captured["headers"]["Authorization"],
            "Bearer test-secret",
        )
        self.assertGreater(captured["timeout"], 0)

    def test_cloud_readiness_probe_authenticates_without_returning_the_key(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return json.dumps({
                    "models": [{"name": "exact-cloud-model"}]
                }).encode("utf-8")

        with patch.dict(os.environ, {
            "OLLAMA_API_KEY": "test-secret",
            "LUTONG_LLM_MODEL": "exact-cloud-model",
        }), patch("prompts.urlopen", return_value=FakeResponse()) as urlopen:
            info = prompts.ollama_info(force=True)
        request = urlopen.call_args.args[0]
        self.assertEqual(
            request.get_header("Authorization"),
            "Bearer test-secret",
        )
        self.assertTrue(info["has_model"])
        self.assertNotIn("test-secret", repr(info))

    def test_cloud_status_and_network_errors_are_safe(self):
        class StatusError(Exception):
            def __init__(self, status_code):
                super().__init__("private diagnostic")
                self.status_code = status_code

        self.assertEqual(
            prompts.friendly_llm_error(StatusError(401)),
            "Ollama Cloud authentication failed.",
        )
        self.assertEqual(
            prompts.friendly_llm_error(StatusError(429)),
            "Ollama Cloud usage limit reached.",
        )
        self.assertEqual(
            prompts.friendly_llm_error(StatusError(503)),
            "The Ollama service is temporarily unavailable.",
        )
        self.assertEqual(
            prompts.friendly_llm_error(TimeoutError()),
            "The Ollama request timed out. Please prompt again.",
        )
        self.assertNotIn("private diagnostic", prompts.friendly_llm_error(StatusError(401)))

    def test_partial_and_none_match_openings_remain_unchanged(self):
        partial = prompts._match_note("partial")
        none = prompts._match_note("none", "unicorn", "Pork Adobo")
        self.assertIn("Heads up, this isn't an exact match.", partial)
        self.assertIn(
            "I don't have a recipe that uses unicorn. The closest thing I can suggest",
            none,
        )
        app_js = (ROOT / "webapp" / "static" / "app.js").read_text(encoding="utf-8")
        self.assertIn('constraints.match === "partial"', app_js)
        self.assertIn('>partial match</span>', app_js)
        self.assertIn("data-source-sentence-index", app_js)
        self.assertIn("· adapted", app_js)
        self.assertNotIn("${recipe.missing.length}", app_js)

    def test_chat_ignores_legacy_mode_field(self):
        body = web_app.ChatIn(
            pantry="chicken",
            messages=[{"role": "user", "content": "chicken"}],
            mode="auto",
        )
        self.assertNotIn("mode", body.model_dump())

    def test_renderer_removes_prompt_scaffolding_and_optional_upgrade_is_data_driven(self):
        fixed_steps = "\n".join(
            f"{i}. {step['text']}" for i, step in enumerate(self.card["steps"], start=1)
        )
        generated = (
            "[NAME] ignored by renderer\n[USE] ignored by renderer\n"
            "[STEPS]\nNumbered steps:\n"
            + fixed_steps
            + "\n[CHANGED] untrusted wording\nOptional one-line: buy pepper"
        )
        rendered, valid = prompts.render_adapted_answer(generated, self.card)
        self.assertTrue(valid)
        self.assertNotIn("[NAME]", rendered)
        self.assertNotIn("Numbered steps:", rendered)
        self.assertNotIn("Optional one-line:", rendered)
        self.assertNotIn("buy", rendered.lower())
        self.assertIn("What changed:", rendered)
        self.assertIn("source_recipe_id=404", prompts._context_prompt(
            "pork, soy sauce", ["pork", "soy sauce"], "", True,
            adapted_card=self.card, staples=get_staples(),
        ))
        self.assertIn("cooking techniques", prompts._context_prompt(
            "pork, soy sauce", ["pork", "soy sauce"], "", True,
            adapted_card=self.card, staples=get_staples(),
        ))
        self.assertNotIn("3 to 6 steps", prompts._context_prompt(
            "pork, soy sauce", ["pork", "soy sauce"], "", True,
            adapted_card=self.card, staples=get_staples(),
        ))

        no_upgrade = dict(self.card, upgrade_ingredients=[])
        no_upgrade_rendered, _ = prompts.render_adapted_answer(generated, no_upgrade)
        self.assertNotIn("Next time", no_upgrade_rendered)

        with_not_used = dict(self.card, not_used_ingredients=["sugar"])
        not_used_rendered, _ = prompts.render_adapted_answer(generated, with_not_used)
        self.assertIn("Not used in this version: sugar", not_used_rendered)

        with_upgrade = dict(self.card, upgrade_ingredients=["vinegar"])
        upgrade_rendered, _ = prompts.render_adapted_answer(generated, with_upgrade)
        self.assertIn("Next time, you could add vinegar.", upgrade_rendered)

    def test_invalid_generation_retries_then_passes_or_raises(self):
        valid = (
            "[NAME] Pork Adobo\n[USE] pork, soy sauce\n[STEPS]\n"
            + "\n".join(
                f"{i}. {step['text']}" for i, step in enumerate(self.card["steps"], start=1)
            )
            + "\n[CHANGED] mocked note"
        )
        invalid = valid.replace(
            f"1. {self.card['steps'][0]['text']}",
            "1. Add shrimp to the pork.",
        )
        responses = iter([invalid, valid])
        prompts_seen = []

        def fake_generate(messages, **_kwargs):
            prompts_seen.append(messages)
            return iter([next(responses)])

        with patch("prompts.cloud_configured", return_value=False), patch(
            "prompts.generate", side_effect=fake_generate
        ):
            answer, validation, fallback = web_app.generate_validated_answer(
                [], self.card, ["pork", "soy sauce"], get_staples(),
                self.lookup,
            )
        self.assertEqual(validation, "retried")
        self.assertIsNone(fallback)
        self.assertNotIn("shrimp", answer)
        self.assertIn("failed recipe-safety validation", prompts_seen[1][-1]["content"])
        self.assertIn("shrimp", prompts_seen[1][-1]["content"])

        with patch("prompts.cloud_configured", return_value=False), patch(
            "prompts.generate", return_value=iter([invalid])
        ):
            answer, validation, fallback = web_app.generate_validated_answer(
                [], self.card, ["pork", "soy sauce"], get_staples(),
                self.lookup,
            )
        self.assertEqual(validation, "fell_back_to_card")
        self.assertIsNone(fallback)
        self.assertNotIn("shrimp", answer)
        self.assertIn(self.card["steps"][0]["text"], answer)

    def test_cloud_failure_uses_configured_local_model(self):
        valid = (
            "[NAME] Pork Adobo\n[USE] pork, soy sauce\n[STEPS]\n"
            + "\n".join(
                f"{i}. {step['text']}" for i, step in enumerate(self.card["steps"], start=1)
            )
        )
        class StatusError(Exception):
            def __init__(self, status_code):
                self.status_code = status_code

        errors = [
            StatusError(401),
            StatusError(429),
            StatusError(503),
            TimeoutError(),
        ]
        for error in errors:
            calls = []

            def fake_generate(messages, *, local_fallback=False):
                calls.append(local_fallback)
                if not local_fallback:
                    raise prompts.LLMUnavailable(
                        prompts.friendly_llm_error(error)
                    )
                return iter([valid])

            with self.subTest(error=type(error).__name__), patch.dict(os.environ, {
                "OLLAMA_API_KEY": "test-secret",
                "OLLAMA_LOCAL_MODEL": "local-model",
            }), patch("prompts.generate", side_effect=fake_generate):
                answer, validation, fallback = web_app.generate_validated_answer(
                    [], self.card, ["pork", "soy sauce"], get_staples(),
                    self.lookup,
                )
            self.assertEqual(calls, [False, True])
            self.assertEqual(validation, "passed")
            self.assertEqual(fallback, "local")
            self.assertNotIn("test-secret", answer)

    def test_cloud_failure_without_local_model_raises(self):
        with patch.dict(os.environ, {
            "OLLAMA_API_KEY": "test-secret",
            "OLLAMA_LOCAL_MODEL": "",
        }), patch(
            "prompts.generate",
            side_effect=prompts.LLMUnavailable("Ollama Cloud authentication failed."),
        ):
            with self.assertRaisesRegex(prompts.LLMUnavailable, "authentication failed"):
                web_app.generate_validated_answer(
                    [], self.card, ["pork", "soy sauce"], get_staples(),
                    self.lookup,
                )

    def test_unvalidated_answer_raises_when_provider_is_unavailable(self):
        with patch("prompts.cloud_configured", return_value=False), patch(
            "prompts.generate",
            side_effect=prompts.LLMUnavailable("Ollama is unavailable."),
        ):
            with self.assertRaisesRegex(prompts.LLMUnavailable, "unavailable"):
                web_app.generate_unvalidated_answer([])

if __name__ == "__main__":
    unittest.main()