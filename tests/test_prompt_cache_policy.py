import unittest

from scripts.prompt_cache_policy import PromptCachePolicy


class PromptCachePolicyTests(unittest.TestCase):
    def test_defaults_to_transparent_pass_through(self):
        policy = PromptCachePolicy.from_env({})

        self.assertEqual(policy.mode, "transparent")
        self.assertTrue(policy.transparent)
        self.assertFalse(policy.preserve_prompts)
        self.assertEqual(policy.thinking_mode, "dynamic")
        self.assertTrue(policy.forward_prompt_cache_key)

    def test_transparency_includes_cache_key_even_if_legacy_flag_is_off(self):
        policy = PromptCachePolicy.from_env({"PROMPT_CACHE_KEY_FORWARD": "0"})

        self.assertTrue(policy.transparent)
        self.assertTrue(policy.forward_prompt_cache_key)

    def test_stable_mode_defaults_to_pinned_thinking_off(self):
        policy = PromptCachePolicy.from_env({"PROMPT_CACHE_MODE": "stable"})

        self.assertTrue(policy.preserve_prompts)
        self.assertFalse(policy.transparent)
        self.assertEqual(policy.thinking_mode, "off")
        self.assertFalse(policy.forward_prompt_cache_key)

    def test_stable_mode_accepts_explicit_thinking_on(self):
        policy = PromptCachePolicy.from_env({
            "PROMPT_CACHE_MODE": "stable",
            "THINKING_MODE": "on",
        })

        self.assertEqual(policy.thinking_mode, "on")

    def test_legacy_mode_retains_optional_cache_key_forwarding(self):
        policy = PromptCachePolicy.from_env({
            "PROMPT_CACHE_MODE": "legacy",
            "PROMPT_CACHE_KEY_FORWARD": "true",
        })

        self.assertFalse(policy.transparent)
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
