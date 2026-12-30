"""Prompt-cache policy for the VS Code gateway.

``transparent`` is the default and preferred mode: the agent's request fields
and end-to-end headers are forwarded to the solver, and the gateway only changes
context when pruning or compaction is required.  ``stable`` and ``legacy`` are
retained as compatibility modes for deployments that explicitly need the older
behavior.  Provider support still cannot be inferred from a URL or server name.
"""
from dataclasses import dataclass
import os
from typing import Mapping, Optional


_CACHE_MODES = ("transparent", "stable", "legacy")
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

    mode: str = "transparent"
    thinking_mode: str = "dynamic"
    forward_prompt_cache_key: bool = True

    @property
    def preserve_prompts(self) -> bool:
        """Whether the compatibility stable mode disables context management."""
        return self.mode == "stable"

    @property
    def transparent(self) -> bool:
        """Whether requests use transparent provider pass-through by default."""
        return self.mode == "transparent"

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> "PromptCachePolicy":
        """Build a policy from environment variables.

        Transparent mode forwards every request field, including
        ``prompt_cache_key``, regardless of the compatibility forwarding flag.
        In stable mode, a dynamic thinking setting resolves to ``off`` so the
        old stable mode cannot flip the template kwarg between turns.
        """
        env = os.environ if env is None else env
        mode = env.get("PROMPT_CACHE_MODE", "transparent").strip().lower()
        if mode not in _CACHE_MODES:
            raise ValueError("PROMPT_CACHE_MODE must be 'transparent', 'stable', or 'legacy'")

        thinking_mode = env.get("THINKING_MODE", "dynamic").strip().lower()
        if thinking_mode not in _THINKING_MODES:
            raise ValueError("THINKING_MODE must be 'dynamic', 'on', or 'off'")
        if mode == "stable" and thinking_mode == "dynamic":
            thinking_mode = "off"

        forward_prompt_cache_key = _env_bool(
            env,
            "PROMPT_CACHE_KEY_FORWARD",
            default=mode == "transparent",
        )
        if mode == "transparent":
            # Transparency includes all request fields, not just this one key.
            forward_prompt_cache_key = True

        return cls(
            mode=mode,
            thinking_mode=thinking_mode,
            forward_prompt_cache_key=forward_prompt_cache_key,
        )
