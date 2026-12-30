import unittest

from scripts.prompt_cache_policy import PromptCachePolicy


class PromptCachePolicyTests(unittest.TestCase):
    def test_defaults_to_existing_legacy_behavior(self):
        policy = PromptCachePolicy.from_env({})

        self.assertEqual(policy.mode, "legacy")
        self.assertFalse(policy.preserve_prompts)
        self.assertEqual(policy.thinking_mode, "dynamic")
        self.assertFalse(policy.forward_prompt_cache_key)

    def test_stable_mode_defaults_to_pinned_thinking_off(self):
        policy = PromptCachePolicy.from_env({"PROMPT_CACHE_MODE": "stable"})

        self.assertTrue(policy.preserve_prompts)
        self.assertEqual(policy.thinking_mode, "off")

    def test_stable_mode_accepts_explicit_thinking_on(self):
        policy = PromptCachePolicy.from_env({
            "PROMPT_CACHE_MODE": "stable",
            "THINKING_MODE": "on",
        })

        self.assertEqual(policy.thinking_mode, "on")

    def test_cache_key_forwarding_is_independent_and_opt_in(self):
        policy = PromptCachePolicy.from_env({"PROMPT_CACHE_KEY_FORWARD": "true"})

        self.assertFalse(policy.preserve_prompts)
        self.assertTrue(policy.forward_prompt_cache_key)

    def test_rejects_invalid_configuration(self):
        with self.assertRaises(ValueError):
            PromptCachePolicy.from_env({"PROMPT_CACHE_MODE": "unknown"})
        with self.assertRaises(ValueError):
            PromptCachePolicy.from_env({"THINKING_MODE": "unknown"})
        with self.assertRaises(ValueError):
            PromptCachePolicy.from_env({"PROMPT_CACHE_KEY_FORWARD": "maybe"})


if __name__ == "__main__":
    unittest.main()
