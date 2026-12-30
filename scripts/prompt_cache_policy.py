"""Provider-aware prompt-cache policy for the VS Code gateway.

The gateway cannot reliably infer KV-cache support from a URL or server name.
Operators must opt in to stable mode after confirming prefix reuse with the
provider's own A/B test.  The default remains the existing context-management
behavior.
"""
from dataclasses import dataclass
import os
from typing import Mapping, Optional


_CACHE_MODES = ("legacy", "stable")
_THINKING_MODES = ("dynamic", "on", "off")
_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}


def _env_bool(env: Mapping[str, str], name: str, default: bool = False) -> bool:
    raw = env.get(name)
    if raw is None:
        return default
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    raise ValueError(f"{name} must be a boolean (1/0, true/false, yes/no, on/off)")


@dataclass(frozen=True)

class PromptCachePolicy:
    """Configuration for gateway prompt mutation and cache-key handling."""

    mode: str = "legacy"
    thinking_mode: str = "dynamic"
    forward_prompt_cache_key: bool = False

    @property
    def preserve_prompts(self) -> bool:
        """Whether the gateway should pass the client prompt through unchanged."""
        return self.mode == "stable"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "PromptCachePolicy":
        """Build a policy from environment variables.

        ``PROMPT_CACHE_MODE=stable`` is an explicit assertion that the provider
        supports prompt/prefix caching.  In stable mode, a dynamic thinking
        setting is resolved to ``off`` so retries and turns cannot flip the
        template kwarg.  Set ``THINKING_MODE=on`` to choose the other stable
        value.  ``PROMPT_CACHE_KEY_FORWARD=1`` independently controls whether
        an OpenAI-compatible ``prompt_cache_key`` is forwarded.
        """
        env = os.environ if env is None else env
        mode = env.get("PROMPT_CACHE_MODE", "legacy").strip().lower()
        if mode not in _CACHE_MODES:
            raise ValueError("PROMPT_CACHE_MODE must be 'legacy' or 'stable'")

        thinking_mode = env.get("THINKING_MODE", "dynamic").strip().lower()
        if thinking_mode not in _THINKING_MODES:
            raise ValueError("THINKING_MODE must be 'dynamic', 'on', or 'off'")
        if mode == "stable" and thinking_mode == "dynamic":
            thinking_mode = "off"

        return cls(
            mode=mode,
            thinking_mode=thinking_mode,
            forward_prompt_cache_key=_env_bool(
                env, "PROMPT_CACHE_KEY_FORWARD", default=False
            ),
        )
