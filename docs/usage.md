# Usage

## Installation

```bash
git clone https://github.com/your-org/oraculo.git
cd oraculo
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Requires: CMake 3.20+, AppleClang 17 on macOS ARM64 (primary), or GCC 13+ on Linux x86_64.

### Optional dependencies

- `llama.cpp` via Homebrew (`brew install llama.cpp`) for GPU inference & quantization
- `yaml-cpp` via Homebrew (`brew install yaml-cpp`) for YAML config support

## Commands

### `oraculo help`

Print available commands and exit.

### `oraculo sensors`

Poll system sensors once and print a JSON snapshot:

```json
{
  "total_ram": 8589934592,
  "available_ram": 3702784000,
  "used_ram": 4887149568,
  "cpu_utilization": 0.45,
  "gpu_utilization": 0.12,
  "gpu_compute_units": 8,
  "gpu_vram": 11453079552
}
```

With `-w` flag, watch sensors every 500 ms:

```bash
oraculo sensors -w
```

### `oraculo workflow`

Run the predefined optimization workflow (sensors -> metrics -> loading -> inference -> optimization), applying all 4 skills in dependency order:

- **MemoryAlloc** — pre-allocate safety margin and config buffer
- **Quantization** — compress model to INT8 or FP16
- **PruningLite** — estimate parameter reduction based on available RAM
- **Profiling** — log estimated speedup from above steps

With `--parallel` flag, agents execute concurrently where dependency order allows (Kahn's algorithm with `std::jthread`):

```bash
oraculo workflow --parallel
```

### `oraculo optimize`

End-to-end optimization with feedback loop:

```bash
oraculo optimize --model /path/to/model.gguf
```

This runs: initial inference pass -> apply optimization -> evaluate outcome -> repeat (max 5 iterations, stops when RAM < 80% used). Uses adaptive blending (70% historical / 30% default) to prevent cycles.

### `oraculo benchmark`

Benchmark a GGUF model with per-layer profiling:

```bash
oraculo benchmark --model /path/to/model.gguf --iterations 50
```

Output: CSV table with columns for iteration, embedding latency, transformer block latencies, output latency, and totals. Useful for comparing pre/post optimization performance.

```csv
iteration,embedding_ms,block_0_ms,...,block_N_ms,output_ms,total_ms
1,1.23,0.45,...,0.42,1.10,123.45
```

### `oraculo model`

Model Hub commands for managing downloaded models.

```bash
# List cached models
oraculo model list

# Download a model from HuggingFace
oraculo model download microsoft/Phi-3-mini-4k-instruct-gguf Phi-3-mini-4k-instruct-q4.gguf

# Audit cached models against trusted sources
oraculo model audit
# Audit a specific model
oraculo model audit microsoft/Phi-3-mini-4k-instruct-gguf
```

Trusted sources (18 organizations): `google`, `microsoft`, `meta`, `mistralai`, `NousResearch`, `TheBloke`, `HuggingFaceH4`, `Qwen`, `01-ai`, `deepseek-ai`, `upstage`, `CohereForAI`, `tiiuae`, `bigcode`, `nomic-ai`, `stabilityai`, `openchat`, `teknium`.

### `oraculo serve`

Start an OpenAI-compatible HTTP server:

```bash
oraculo serve --port 8080 --model /path/to/model.gguf
```

With config file:

```bash
oraculo serve --config config/default_config.json
```

#### Endpoints

**GET /health**

```json
{
  "status": "ok",
  "model": "gemma-2-2b-it-Q4_K_M.gguf",
  "ram_used_pct": 45.2
}
```

**GET /v1/models**

```json
{
  "object": "list",
  "data": [
    {
      "id": "gemma-2-2b-it-Q4_K_M.gguf",
      "object": "model",
      "created": 1717800000,
      "owned_by": "oraculo"
    }
  ]
}
```

**POST /v1/chat/completions**

```json
{
  "model": "gemma-2-2b-it-Q4_K_M.gguf",
  "messages": [
    {"role": "user", "content": "What is 2+2?"}
  ],
  "max_tokens": 100,
  "temperature": 0.7
}
```

Response:

```json
{
  "id": "chatcmpl-001",
  "object": "chat.completion",
  "created": 1717800010,
  "model": "gemma-2-2b-it-Q4_K_M.gguf",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "4"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 1,
    "total_tokens": 13
  }
}
```

### `oraculo help-json`

Print the full workflow spec as machine-readable JSON.

---

## Memory System

Persistent memory across sessions with semantic search. Entries are stored in `~/.cache/oraculo/memory.json`.

```bash
# List recent entries
oraculo memory list

# Semantic search (top-k results)
oraculo memory search "model architecture" 5

# Add an entry
oraculo memory add architecture "Qwen3.5-4B uses hybrid GatedDeltaNet + attention, MTP layer"

# Add entry from stdin
echo "Long content here..." | oraculo memory add code

# Remove an entry
oraculo memory remove mem_1712345678_0
```

Each entry has: `id`, `type` (spec/decision/pattern/bugfix/code/interaction), `content`, `tags`, `created_at`, and optionally an `embedding` vector.

Search is hybrid:
- **Vector similarity** (70%) — cosine distance between stored embeddings and query embedding
- **Keyword scoring** (30%) — TF-IDF-like term matching with positional boost
- **Tag boost** — matching tags add 0.3 per match

Embeddings are generated via `ModelBackend::embed()` when a llama.cpp backend is available. The backend first tries `llama_get_embeddings()`, falling back to last-token logits (first 512 dimensions) for generation-only models.

---

## Spec-Driven Development

Generate specifications, implementations, and tests from a natural language request using an LLM.

```bash
# Basic usage (auto-loads default model)
oraculo spec "Add a REST API endpoint for user authentication with JWT"

# Read request from file
oraculo spec --file docs/feature_request.txt

# Specify model
oraculo spec --model models/Qwen_Qwen3.5-4B-Q4_K_M.gguf "Create a RateLimiter class in C++"
```

The pipeline:
1. **Context retrieval** — searches memory for relevant past specs, decisions, and code
2. **Spec generation** — LLM produces a detailed specification (overview, requirements, API design, data model, implementation details, test plan)
3. **Code generation** — LLM implements the spec as production-ready code
4. **Test evaluation** — LLM analyzes code against the spec for correctness
5. **Memory storage** — spec, code, and results are saved to persistent memory

Output: spec text, generated code, test results, and `generated_output.txt` file.

---

## RAG (Retrieval-Augmented Generation)

When serving with `oraculo serve`, the server automatically enhances chat completions with relevant memory:

```bash
oraculo serve --model Qwen35=models/Qwen_Qwen3.5-4B-Q4_K_M.gguf --agent-mode
```

On each `/v1/chat/completions` request, the server:
1. Extracts the last user message as a query
2. Searches memory for the top-3 most relevant entries
3. Injects the retrieved context into the system message
4. Generates the response with the enriched context

This works for both streaming and non-streaming responses. No client-side changes needed.

---

## Embeddings

The `embed()` method is available on all model backends:

```cpp
// Virtual method on ModelBackend
virtual std::vector<float> embed(const std::string& text);
```

- **LlamaBackend**: full embedding support via `llama_decode()` + `llama_get_embeddings()`. Falls back to last-token logits if the model doesn't expose native embeddings (capped at 512 dimensions).
- **CpuBackend / default**: returns empty vector (embeddings not supported).

The MemoryStore uses the embedder function automatically. To attach an embedder:

```bash
# Serve with embedding-enabled memory
oraculo serve --model Qwen35=models/Qwen_Qwen3.5-4B-Q4_K_M.gguf
# Memory is automatically populated as you interact
```

---

## Tool Calling & Agent Mode

The server supports OpenAI-compatible tool calling with `--agent-mode` for optimal agent defaults.

```bash
oraculo serve --port 8080 \
  --model Qwen35=models/Qwen_Qwen3.5-4B-Q4_K_M.gguf \
  --agent-mode
```

`--agent-mode` sets:
- Default temperature to 0.6, top_p to 0.95 (only when not explicitly provided by the client)
- Injects a system prompt: "You are an AI coding agent..."
- Compatible with tool calling, streaming, and non-streaming responses

### Tool Call Detection

Tool calls are detected in the model output by parsing for `{"name": "...", "arguments": {...}}`:

- **Non-streaming**: full response is parsed, tool calls are extracted and returned in the standard OpenAI `tool_calls` format
- **Streaming**: content is buffered during streaming; after generation completes, the buffer is parsed for tool calls. If found, the final SSE chunk sends `finish_reason: "tool_calls"` with `delta.tool_calls` instead of `delta.content`.

Tool definitions are injected into the system message with an XML `<tools>` block and a strict JSON-only instruction.

### Example: Tool Calling Request

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen35",
    "messages": [{"role": "user", "content": "What is the weather in Paris?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Get weather for a city",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {"type": "string"}
          },
          "required": ["location"]
        }
      }
    }],
    "tool_choice": "auto"
  }'
```

---

## Config

Configuration is loaded from `config/default_config.json`:

```json
{
  "initial_model_path": "./models/gemma-2-2b-it-Q4_K_M.gguf",
  "memory_safety_margin_pct": 5.0,
  "memory_safety_min_bytes": 67108864,
  "memory_safety_max_bytes": 536870912,
  "gpu_layers": -1,
  "offload_kqv": true,
  "context_size": 4096,
  "quantization_params": {
    "type": "q4_k_m"
  }
}
```

Values can be overridden via command-line flags.

---

## Continue.dev Integration

### Quick Setup

```bash
# Generate Continue config automatically
oraculo setup continue
```
This creates `.continue/config.yaml` with model entry (tool_use + agent capabilities), tab autocomplete, and slash commands.

### Manual Setup

1. Start the server with agent mode:
```bash
oraculo serve --port 8080 --agent-mode \
  --model Qwen35=models/Qwen_Qwen3.5-4B-Q4_K_M.gguf
```

2. In VS Code Continue extension, add to `.continue/config.yaml`:
```yaml
models:
  - name: Qwen35
    provider: openai
    role: model
    model: Qwen35
    apiBase: http://localhost:8080/v1
    apiType: openai
    capabilities:
      - tool_use
      - agent
    apiKey: none

tabAutocompleteModel:
  title: Qwen35
  provider: openai
  model: Qwen35
  apiBase: http://localhost:8080/v1
  apiKey: none

experimental:
  fastChecks: true
```

3. Reload VS Code (Developer: Reload Window) and select "Qwen35" as your model.

4. Use `/edit` and `/comment` slash commands, or write code and use Ctrl+I for inline agent mode with tool calling.
