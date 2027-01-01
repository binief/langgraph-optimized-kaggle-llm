# LangGraph-Optimized Kaggle LLM Gateway

Run **`Qwen3.8-27B`** on Kaggle (`GPU T4 x2`) using prebuilt **`llama.cpp`** (`llama-server`) paired with a **LangGraph + FastAPI** orchestration gateway for VS Code coding agents (Cline, Roo Code, Continue, Kilo Code, OpenCode) and OpenAI-compatible clients.

## Notebooks
- **`qwen38_27b_vscode_gateway.ipynb`** *(Recommended / latest)* — Dual-model VS Code coding gateway:
  - **Solver (`:8000` on GPU):** `Qwen3.8-27B-UD-IQ4_XS` (`32K` context, `-np 1`, quantized KV cache, Flash Attention, Jinja).
  - **Compactor / Router (`:8001` on GPU 1 or CPU):** `Qwen3-1.7B-Q8_0` (`8K` context).
  - **LangGraph Gateway (`:8080`):** transparent provider forwarding by default, with threshold-gated tool pruning/compaction, SQLite summary caching, latest-user retention, response relay, and `/gateway/metrics`. Compatibility modes retain normalization, routing, offloading, and loop guards.
- **`qwen38_27b_langgraph_demo.ipynb`** — Multi-step LangGraph tool-calling demo with mock REST APIs.
- **`qwen38_27b_openai_server.ipynb`** — Minimal prebuilt `llama.cpp` server for `Qwen3.8-27B` with Cloudflare Tunnel.
- **`ligguf_openai_server.ipynb`** — Lightweight CPU-only LiGGUF server for smaller LLaMA/Qwen3 GGUF models.

## Python scripts
Application code is kept in the repository's `scripts/` directory rather than embedded in notebook cells:

- `scripts/langgraph_vscode_gateway.py` — recommended VS Code-agent gateway.
  Open `/` on the gateway port to see the solver’s built-in web UI (if enabled). The gateway serves the solver root, common static assets, `/props`, `/models`, and the read-only (GET/HEAD) monitor routes `/mcp` and `/api/expert-heat`. `/v1/chat/completions` still runs through LangGraph. UIs requiring other native endpoints may have limited functionality.
  For Strata, open `/#monitor`. `/health` and `/metrics` now always return solver data, even behind proxies that strip browser headers. Update gateway checks to use `/gateway/health` and `/gateway/metrics`. Keep the gateway private or require authentication: solver metrics can include request history.
- `scripts/langgraph_gateway.py` and `scripts/mock_api.py` — multi-step LangGraph demo.
- `scripts/ligguf_server.py` — LiGGUF OpenAI-compatible API server.

The notebooks that use these scripts clone this repository into `/kaggle/working/langgraph-optimized-kaggle-llm` and launch the scripts from that checkout. Keep **Internet: ON** in Kaggle so cloning the repository and downloading the model/dependencies work.

## Quick Start (Kaggle)
1. Import `qwen38_27b_vscode_gateway.ipynb` into Kaggle.
2. Enable **Accelerator: GPU T4 x2** and **Internet: ON**.
3. Run all cells top to bottom.
4. Copy the `https://*.trycloudflare.com` URL printed in Section 7 and set your VS Code agent to:
   - **Provider:** OpenAI Compatible
   - **Base URL:** `https://<your-tunnel>.trycloudflare.com/v1`
   - **Model ID:** `qwen3.8-27b`
   - **API Key:** `not-needed`

## Transparent prompt forwarding and context management

The gateway defaults to `PROMPT_CACHE_MODE=transparent`. On this path it forwards
the agent's original JSON body and end-to-end headers to the solver, including
arbitrary request fields, `chat_template_kwargs`, sampling values, metadata, and
`prompt_cache_key`. If no context mutation is needed, the original body bytes are
forwarded unchanged. Hop-by-hop headers and recalculated transport headers such
as `Host` and `Content-Length` are handled by the HTTP client.

LangGraph performs context management only when required:

- tool pruning waits until the soft context threshold;
- compaction waits until the hard context threshold; and
- compaction preserves the original leading system messages and places the
  summary after them instead of merging it into the stable system block. Set
  `PROMPT_CACHE_PREFIX_MESSAGES=N` to preserve at least the first N messages
  as well as the complete leading system block (the default `0` preserves only
  that system block).

The transparent path does not offload requests, rewrite model/sampling/thinking
fields, inject guard text, repair responses, or retry normal generation. If the
solver explicitly returns `exceed_context_size_error`, the gateway makes one
forced-compaction retry with the same agent fields and headers; other errors are
relayed without a retry. Post-graph `graph_prompt` and `graph_head3` fingerprints
are available for diagnostics.

Keep `SOLVER_CTX` synchronized with the solver's `-c` setting and restart the
gateway after changing it. Explicit `*_WATERMARK_CHARS` environment overrides
take precedence over the derived values.

No `PROMPT_CACHE_MODE`, `THINKING_MODE`, or `PROMPT_CACHE_KEY_FORWARD` setting is
required for transparent forwarding. `stable` and `legacy` remain compatibility
modes; their thinking and cache-key flags apply only to those modes. Provider
cache support still must be verified with a direct solver A/B test such as
`python scripts/prefix_cache_test.py --base http://127.0.0.1:8000`; a gateway
mode cannot create provider-side caching that is unavailable. Keep agent-supplied
values fixed during cache comparisons; transparent mode forwards any intentional
thinking change rather than hiding it.
