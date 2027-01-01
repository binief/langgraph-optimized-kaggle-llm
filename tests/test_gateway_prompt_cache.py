import asyncio
import json
import os
from pathlib import Path
import sys

import pytest

pytest.importorskip("fastapi")
httpx = pytest.importorskip("httpx")
pytest.importorskip("langgraph")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
os.environ.setdefault("CACHE_DB_PATH", "/tmp/langgraph_gateway_prompt_cache_tests.db")
import langgraph_vscode_gateway as gateway


def _state(messages, **payload_fields):
    payload = {
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": True},
    }
    payload.update(payload_fields)
    return {"payload": payload}


def test_transparent_normalization_preserves_every_request_field(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    raw = {
        "messages": [
            {"role": "developer", "content": [{"type": "text", "text": "rule"}]},
            {"role": "user", "content": "question"},
            {"role": "system", "content": "late instruction"},
        ],
        "prompt_cache_key": "client-key",
        "metadata": {"agent": "value"},
        "reasoning_effort": "high",
        "store": {"arbitrary": True},
        "temperature": 0.77,
    }

    result = gateway.normalize_payload(raw)

    assert result == raw


def test_transparent_routing_does_not_change_agent_values(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    state = _state(
        [{"role": "user", "content": "question"}],
        chat_template_kwargs={"enable_thinking": False, "other": "preserved"},
        temperature=0.77,
        metadata={"agent": "value"},
    )
    original = state["payload"].copy()

    result = gateway.analyze_and_route_node(state)

    assert result["payload"] == original
    assert result["payload"]["chat_template_kwargs"]["enable_thinking"] is False
    assert result["enable_thinking"] is False


def test_transparent_pruning_waits_for_context_threshold(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 100000)
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "tool", "content": "line\n" * 100},
        {"role": "user", "content": "question"},
    ]

    result = gateway.prune_tool_outputs_node(_state(messages))

    assert result["pruned_count"] == 0
    assert result["payload"]["messages"] == messages


def test_transparent_pruning_preserves_leading_system(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 1)
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "tool", "content": "line with enough characters\n" * 100},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
        {"role": "assistant", "content": "answer again"},
        {"role": "assistant", "content": "intermediate answer"},
        {"role": "user", "content": "latest question"},
    ]

    result = gateway.prune_tool_outputs_node(_state(messages))

    assert result["pruned_count"] == 1
    assert result["payload"]["messages"][0] == messages[0]
    assert result["payload"]["messages"][1]["content"] != messages[1]["content"]


def test_transparent_compaction_keeps_stable_head_and_places_summary_after_it(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "LOW_WATERMARK_CHARS", 1)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 2)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 3)

    async def fake_summary(messages):
        return "cached summary"

    monkeypatch.setattr(gateway, "summarize_with_compactor", fake_summary)
    messages = [
        {"role": "system", "content": "stable system"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "tool", "content": "old tool output"},
        {"role": "user", "content": "latest question"},
    ]

    result = asyncio.run(gateway.compact_context_node(_state(messages)))

    compacted = result["payload"]["messages"]
    assert result["compacted"] is True
    assert compacted[0] == messages[0]
    assert compacted[1]["role"] == "user"
    assert "cached summary" in compacted[1]["content"]
    assert compacted[-1] == messages[-1]
    assert len(compacted) == 3


def test_transparent_compaction_preserves_complete_leading_system_block(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PREFIX_MESSAGES", 0)
    monkeypatch.setattr(gateway, "LOW_WATERMARK_CHARS", 1)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 2)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 3)

    async def fake_summary(messages):
        return "cached summary"

    monkeypatch.setattr(gateway, "summarize_with_compactor", fake_summary)
    messages = [
        {"role": "system", "content": "system one"},
        {"role": "system", "content": "system two"},
        {"role": "system", "content": "system three"},
        {"role": "user", "content": "old question"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "latest question"},
    ]

    result = asyncio.run(gateway.compact_context_node(_state(messages)))

    compacted = result["payload"]["messages"]
    assert result["compacted"] is True
    assert compacted[:3] == messages[:3]
    assert compacted[3]["role"] == "user"
    assert "cached summary" in compacted[3]["content"]
    assert compacted[-1] == messages[-1]


def test_transparent_compaction_preserves_configured_message_prefix(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PREFIX_MESSAGES", 2)
    monkeypatch.setattr(gateway, "LOW_WATERMARK_CHARS", 1)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 2)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 3)

    async def fake_summary(messages):
        return "cached summary"

    monkeypatch.setattr(gateway, "summarize_with_compactor", fake_summary)
    messages = [
        {"role": "system", "content": "stable system"},
        {"role": "user", "content": "stable context"},
        {"role": "assistant", "content": "old answer"},
        {"role": "tool", "content": "old tool output"},
        {"role": "user", "content": "latest question"},
    ]

    result = asyncio.run(gateway.compact_context_node(_state(messages)))

    compacted = result["payload"]["messages"]
    assert result["compacted"] is True
    assert compacted[:2] == messages[:2]
    assert compacted[2]["role"] == "user"
    assert "cached summary" in compacted[2]["content"]
    assert compacted[-1] == messages[-1]


def test_transparent_compaction_is_noop_below_hard_threshold(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 10)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 100000)
    messages = [
        {"role": "system", "content": "stable"},
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]

    result = asyncio.run(gateway.compact_context_node(_state(messages)))

    assert result["compacted"] is False
    assert result["payload"]["messages"] == messages


def test_transparent_context_nodes_leave_unusual_payloads_untouched(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    payload = {
        "messages": "provider-owned value",
        "chat_template_kwargs": "provider-owned value",
        "metadata": {"agent": "value"},
    }
    state = {"payload": payload}

    pruned = gateway.prune_tool_outputs_node(state)
    compacted = asyncio.run(gateway.compact_context_node(state))
    routed = gateway.analyze_and_route_node(state)

    assert pruned["payload"] == payload
    assert compacted["payload"] == payload
    assert routed["payload"] == payload


def test_transparent_endpoint_relays_unusual_payload_without_gateway_validation(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    captured = {}

    class FakeUpstream:
        def build_request(self, method, url, content, headers):
            captured["content"] = content
            captured["headers"] = dict(headers)
            return httpx.Request(method, url, content=content, headers=headers)

        async def send(self, request, stream=False):
            return httpx.Response(200, content=b'{"ok":true}', request=request)

    monkeypatch.setattr(gateway, "http_client", FakeUpstream())
    raw = b'{"messages":7,"chat_template_kwargs":"provider-value","metadata":{"agent":"value"}}'
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(raw)).encode()),
            (b"x-agent-value", b"preserved"),
        ],
        "client": ("127.0.0.1", 1234),
        "server": ("127.0.0.1", 8085),
    }
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": raw, "more_body": False}
        return {"type": "http.disconnect"}

    response = asyncio.run(gateway.chat_completions(gateway.Request(scope, receive)))

    assert response.status_code == 200
    assert response.body == b'{"ok":true}'
    assert captured["content"] == raw
    assert captured["headers"]["x-agent-value"] == "preserved"


@pytest.mark.parametrize("stream", [False, True])
def test_transparent_context_limit_forces_compaction_and_retries_once(monkeypatch, stream):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", True)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PREFIX_MESSAGES", 0)
    monkeypatch.setattr(gateway, "SOFT_WATERMARK_CHARS", 100000)
    monkeypatch.setattr(gateway, "HIGH_WATERMARK_CHARS", 100000)
    monkeypatch.setattr(gateway, "LOW_WATERMARK_CHARS", 1)

    async def fake_summary(messages):
        return "forced summary"

    monkeypatch.setattr(gateway, "summarize_with_compactor", fake_summary)
    body = {
        "messages": [
            {"role": "system", "content": "stable system"},
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
            {"role": "tool", "content": "old tool output"},
            {"role": "user", "content": "latest question"},
        ],
        "metadata": {"agent": "value"},
        "chat_template_kwargs": {"enable_thinking": False},
        "stream": stream,
    }
    raw = json.dumps(body, separators=(",", ":")).encode()
    calls = []
    context_error = {
        "error": {
            "code": 400,
            "message": "request (25461 tokens) exceeds the available context size (24064 tokens)",
            "type": "exceed_context_size_error",
            "n_prompt_tokens": 25461,
            "n_ctx": 24064,
        }
    }

    async def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(400, json=context_error)
        if stream:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=b"data: [DONE]\n\n",
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    async def run_request():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        monkeypatch.setattr(gateway, "http_client", client)
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "query_string": b"",
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(raw)).encode()),
                (b"x-agent-value", b"preserved"),
            ],
            "client": ("127.0.0.1", 1234),
            "server": ("127.0.0.1", 8085),
        }
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": raw, "more_body": False}
            return {"type": "http.disconnect"}

        try:
            response = await gateway.chat_completions(gateway.Request(scope, receive))
            if stream:
                chunks = []
                async for chunk in response.body_iterator:
                    chunks.append(chunk)
                response_body = b"".join(chunks)
            else:
                response_body = response.body
            return response, response_body
        finally:
            await client.aclose()

    response, response_body = asyncio.run(run_request())

    assert response.status_code == 200
    assert len(calls) == 2
    assert calls[0].content == raw
    assert calls[0].headers["x-agent-value"] == "preserved"
    assert calls[1].headers["x-agent-value"] == "preserved"
    forwarded = json.loads(calls[1].content)
    assert forwarded["messages"][0] == body["messages"][0]
    assert forwarded["messages"][1]["role"] == "user"
    assert "forced summary" in forwarded["messages"][1]["content"]
    assert forwarded["messages"][-1] == body["messages"][-1]
    assert forwarded["metadata"] == body["metadata"]
    assert forwarded["chat_template_kwargs"] == body["chat_template_kwargs"]
    assert forwarded["stream"] is stream
    if stream:
        assert response_body == b"data: [DONE]\n\n"


def test_context_limit_error_detection_is_narrow():
    context_error = json.dumps({
        "error": {"code": 400, "type": "exceed_context_size_error"}
    }).encode()
    other_error = json.dumps({
        "error": {"code": 400, "type": "invalid_request_error"}
    }).encode()

    assert gateway._is_context_limit_error(400, context_error)
    assert not gateway._is_context_limit_error(500, context_error)
    assert not gateway._is_context_limit_error(400, other_error)


def test_request_header_forwarding_preserves_end_to_end_headers(monkeypatch):
    request = gateway.Request({
        "type": "http",
        "method": "POST",
        "headers": [
            (b"host", b"gateway"),
            (b"content-length", b"123"),
            (b"connection", b"keep-alive"),
            (b"authorization", b"secret"),
            (b"x-agent-value", b"preserved"),
            (b"content-type", b"application/json"),
        ],
    })

    headers = gateway._request_headers_for_upstream(request)

    assert ("authorization", "secret") in headers
    assert ("x-agent-value", "preserved") in headers
    assert ("content-type", "application/json") in headers
    assert not any(key in {"host", "content-length", "connection"} for key, _ in headers)


def test_stable_compatibility_mode_still_pins_thinking(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", False)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", True)
    monkeypatch.setattr(gateway, "THINKING_MODE", "off")
    state = _state([{"role": "user", "content": "error: failed"}])

    result = gateway.analyze_and_route_node(state)

    assert result["payload"]["chat_template_kwargs"]["enable_thinking"] is False
    assert gateway.METRICS["guard_hints_inserted"] >= 0


def test_legacy_normalization_still_merges_and_strips_key(monkeypatch):
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", False)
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
    monkeypatch.setattr(gateway, "TRANSPARENT_MODE", False)
    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", True)
    monkeypatch.setattr(gateway, "THINKING_MODE", "on")
    assert gateway.thinking_loop_retry_allowed() is False

    monkeypatch.setattr(gateway, "PROMPT_CACHE_PRESERVE", False)
    monkeypatch.setattr(gateway, "THINKING_MODE", "on")
    assert gateway.thinking_loop_retry_allowed() is False

    monkeypatch.setattr(gateway, "THINKING_MODE", "dynamic")
    assert gateway.thinking_loop_retry_allowed() is True
