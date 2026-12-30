import asyncio
import os
from pathlib import Path
import sys

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
pytest.importorskip("langgraph")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
os.environ.setdefault("CACHE_DB_PATH", "/tmp/langgraph_gateway_prompt_cache_tests.db")
import langgraph_vscode_gateway as gateway


def _state(messages):
    return {
        "payload": {
            "messages": messages,
            "chat_template_kwargs": {"enable_thinking": True},
        }
    }


def test_stable_normalization_preserves_messages_and_forwards_key(monkeypatch):
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", True)
    monkeypatch.setattr(gateway, "FORWARD_PROMPT_CACHE_KEY", True)
    raw = {
        "messages": [
            {"role": "developer", "content": [{"type": "text", "text": "rule"}]},
            {"role": "user", "content": "question"},
            {"role": "system", "content": "late instruction"},
        ],
        "prompt_cache_key": "client-key",
        "metadata": "not-forwarded",
    }

    result = gateway.normalize_payload(raw)

    assert result["messages"] == raw["messages"]
    assert result["prompt_cache_key"] == "client-key"
    assert "metadata" not in result


def test_stable_nodes_do_not_mutate_prompt_or_thinking(monkeypatch):
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", True)
    monkeypatch.setattr(gateway, "THINKING_MODE", "off")
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 1)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 2)
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "tool", "content": "line\n" * 100},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "assistant", "content": "answer again"},
        {"role": "assistant", "content": "intermediate answer"},
        {"role": "user", "content": "error: failed"},
    ]
    state = _state(messages)

    pruned = gateway.prune_tool_outputs_node(state)
    compacted = asyncio.run(gateway.compact_context_node(state))
    routed = gateway.analyze_and_route_node(state)

    assert pruned["pruned_count"] == 0
    assert compacted["compacted"] is False
    assert routed["payload"]["messages"] == messages
    assert routed["payload"]["chat_template_kwargs"]["enable_thinking"] is False
    assert gateway.METRICS["guard_hints_skipped"] >= 1


def test_legacy_normalization_still_merges_and_strips_key(monkeypatch):
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "FORWARD_PROMPT_CACHE_KEY", False)
    raw = {
        "messages": [
            {"role": "user", "content": "question"},
            {"role": "system", "content": "late instruction"},
        ],
        "prompt_cache_key": "client-key",
    }

    result = gateway.normalize_payload(raw)

    assert result["messages"][0]["role"] == "system"
    assert "prompt_cache_key" not in result


def test_retry_policy_only_allows_legacy_dynamic_mode(monkeypatch):
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", True)
    monkeypatch.setattr(gateway, "THINKING_MODE", "on")
    assert gateway.thinking_loop_retry_allowed() is False

    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "THINKING_MODE", "on")
    assert gateway.thinking_loop_retry_allowed() is False

    monkeypatch.setattr(gateway, "THINKING_MODE", "dynamic")
    assert gateway.thinking_loop_retry_allowed() is True
