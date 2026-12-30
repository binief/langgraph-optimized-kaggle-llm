#!/usr/bin/env python3
"""Diagnose llama-server KV prefix reuse (run on the Kaggle box).

Sends four carefully-controlled conversations to an OpenAI-compatible
endpoint and judges reuse by WALL TIME vs prompt length (not log format):

  A1  base conversation,  enable_thinking=true    cold baseline (full price)
  A2  byte-identical A1,  enable_thinking=true    pure cache-hit test
  A3  byte-identical A1,  enable_thinking=false   template-kwarg test: A2 vs A3
                                                  differ ONLY in the kwarg
  B   base + appended turn, enable_thinking=false append-only test: A3 vs B
                                                  differ only by the tail

Usage:
  python prefix_cache_test.py --base http://127.0.0.1:8085   # via gateway
  python prefix_cache_test.py --base http://127.0.0.1:8080   # solver direct
  python prefix_cache_test.py --base ... --tokens 1500 --model qwen3.8-27b

The default transparent gateway mode forwards the agent's enable_thinking value.
Against a compatibility stable-mode gateway, the gateway pins it instead, so A3
verifies that pinning rather than intentionally testing a client-side kwarg flip.

Verdicts (also the exit code):
  0  all fast - prefix reuse is healthy; remaining prefill is new tokens only
  10 A2 slow  - server-side prefix cache is not working (llama-server side;
                no gateway change can fix this - check server flags/logs)
  11 A2 fast, A3 slow - enable_thinking flips change the rendered prompt or
                cache key; transparent mode forwards that agent choice. Use a
                fixed value for cache comparisons, or compatibility stable mode
                with THINKING_MODE=on (or off) to pin it intentionally
  12 A3 fast, B slow  - early prompt content changes between turns; diff the
                gateway's post-graph [Prefix] graph_prompt/graph_head3 lines
                across two real turns (client edit vs gateway mutation)
  2  request/transport error
"""
import argparse
import json
import sys
import time
import urllib.request

UNIT = (
    "Repository state entry: module paths, invariants and prior decisions "
    "are recorded factually and kept short for later turns. "
)


def build_base(target_chars: int):
    filler = UNIT * max(1, target_chars // len(UNIT))
    return [
        {"role": "system", "content": "You are a careful coding assistant working inside an IDE agent."},
        {"role": "user", "content": "Context dump follows.\n" + filler},
        {"role": "assistant", "content": "Understood; context retained."},
        {"role": "user", "content": "Question one: which file defines the entry point?"},
    ]


def build_extended(target_chars: int):
    return build_base(target_chars) + [
        {"role": "assistant", "content": "The entry point is defined in main.py."},
        {"role": "user", "content": "Question two: which module does it import first?"},
    ]


def make_payload(messages, think, model, max_tokens):
    return {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "chat_template_kwargs": {"enable_thinking": think},
    }


def call(base, payload, timeout):
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.load(resp)
    elapsed = time.monotonic() - started
    if isinstance(body, dict) and body.get("error"):
        raise RuntimeError(body["error"])
    usage = body.get("usage") or {}
    return elapsed, usage.get("prompt_tokens"), usage.get("completion_tokens")


def main():
    ap = argparse.ArgumentParser(description="llama-server KV prefix-reuse A/B test")
    ap.add_argument("--base", required=True, help="OpenAI base URL (gateway :8085 or solver :8080, .../v1 optional)")
    ap.add_argument("--model", default="qwen3.8-27b")
    ap.add_argument("--tokens", type=int, default=1500, help="approx shared-prefix size in tokens")
    ap.add_argument("--max-tokens", type=int, default=16, help="decode budget per call (keeps decode time small)")
    ap.add_argument("--timeout", type=float, default=900.0, help="per-request timeout seconds")
    args = ap.parse_args()

    base = args.base.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"

    target_chars = int(args.tokens * 3.75)
    base_msgs = build_base(target_chars)
    ext_msgs = build_extended(target_chars)

    tests = [
        ("A1 baseline      think=on ", base_msgs, True),
        ("A2 identical     think=on ", base_msgs, True),
        ("A3 identical     think=off", base_msgs, False),
        ("B  appended turn think=off", ext_msgs, False),
    ]

    results = []
    for label, msgs, think in tests:
        payload = make_payload(msgs, think, args.model, args.max_tokens)
        print(f"-> {label} ...", flush=True)
        try:
            elapsed, ptoks, ctoks = call(base, payload, args.timeout)
        except Exception as exc:
            print(f"   FAILED: {exc}", file=sys.stderr)
            sys.exit(2)
        results.append({"label": label, "elapsed": elapsed, "ptoks": ptoks or 0, "ctoks": ctoks or 0})
        rate = (ptoks or 0) / elapsed if elapsed and ptoks else 0.0
        print(f"   {elapsed:8.1f}s  prompt={ptoks} completion={ctoks}  eff={rate:6.1f} t/s", flush=True)

    a1, a2, a3, b = results

    def score(r):
        """Ratio of actual wall time to full-price expectation (scaled from A1)."""
        if not a1["ptoks"] or not r["ptoks"]:
            return None, False
        expected_full = a1["elapsed"] * (r["ptoks"] / a1["ptoks"])
        ratio = r["elapsed"] / expected_full if expected_full else 999.0
        return ratio, ratio < 0.5

    print("\n--- verdicts (ratio = wall time / full-price expectation; <0.5 = reuse) ---")
    rows = [("A1", a1), ("A2 identical", a2), ("A3 kwarg-flip", a3), ("B  append", b)]
    oks = {}
    for name, r in rows:
        ratio, ok = score(r)
        oks[name.split()[0]] = ok
        ratio_s = f"{ratio:.2f}" if ratio is not None else "n/a"
        tag = "baseline" if name == "A1" else ("REUSE" if ok else "FULL PRICE")
        print(f"  {name:16s} {r['elapsed']:8.1f}s  ratio={ratio_s:>5s}  {tag}")

    if not oks.get("A2"):
        print("\nVERDICT [exit 10]: server-side prefix cache not working - A2 reprocessed an "
              "identical prompt in full. Check llama-server flags/logs; no gateway change can fix this.")
        sys.exit(10)
    if not oks.get("A3"):
        print("\nVERDICT [exit 11]: enable_thinking flips change the rendered prompt or cache key "
              "(A3 full price, A2 reused). Transparent mode forwards the agent's choice; use a fixed "
              "value for cache comparisons, or compatibility stable mode with THINKING_MODE=on (or off) "
              "to pin it intentionally.")
        sys.exit(11)
    if not oks.get("B"):
        print("\nVERDICT [exit 12]: append-only reuse broken while identical prompts reuse - early prompt "
              "content changes between turns. Diff the gateway's post-graph [Prefix] graph_prompt/"
              "graph_head3 lines across two real turns to split client vs gateway blame.")
        sys.exit(12)
    print("\nVERDICT [exit 0]: prefix reuse healthy - identical, kwarg-flip and append-only prompts all hit cache.")
    sys.exit(0)


if __name__ == "__main__":
    main()
