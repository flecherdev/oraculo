# oraculo

**Dynamic AI model size optimizer and resource-aware inference engine.**

Oraculo is a modular C++20 framework that loads large AI models (GGUF format), monitors hardware resources in real time, and dynamically applies optimizations (quantization, pruning, memory compaction, GPU offloading) to fit within available RAM/VRAM and compute constraints.

[![C++20](https://img.shields.io/badge/C++-20-blue.svg)](https://en.cppreference.com/w/cpp/20)
[![CMake](https://img.shields.io/badge/CMake-3.20%2B-brightgreen)](https://cmake.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Features

- **Resource-Aware Optimization** — Monitors CPU, RAM, VRAM, GPU utilization in real time; auto-selects quantization/pruning/offload when memory is constrained
- **Model Hub** — Download, cache, SHA256-verify, and audit models from HuggingFace; trusted-sources whitelist
- **llama.cpp Integration** — GPU offloading via Metal (Apple Silicon), advanced sampling (temperature, top-k, top-p), configurable KV-cache (n_ctx up to 4096+)
- **Real Quantization** — Calls `llama_model_quantize()` for actual GGUF conversion (Q4_K_M, Q5_K_M, Q8_0, FP16, etc.)
- **Smart GPU Offloading** — `compute_optimal_gpu_layers()` heuristic with 15% VRAM reserve for KV cache; `LayerOffload` optimization type
- **Feedback Loop** — Records outcome of every optimization; adaptive blending (70% historical / 30% default); cycle prevention (skips after 2/3 consecutive failures)
- **Per-Layer Profiling** — Benchmark models with per-layer latency/memory estimation, export to CSV
- **Concurrent Agents** — Parallel agent execution via `std::jthread` with Kahn's algorithm for dependency resolution
- **Cross-Platform** — macOS (sysctl, Mach, IOKit for GPU), Linux (/proc, NVML for NVIDIA GPUs)
- **Zero External Dependencies** — Bundled JSON parser, header-only Logger; YAML support optional via yaml-cpp

---

## Quick Start

```bash
git clone https://github.com/your-org/oraculo.git
cd oraculo
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/oraculo_cli help
```

### Prerequisites

- CMake 3.20+
- C++20 compiler (Clang 16+, GCC 11+, MSVC 2022+)
- Optional: llama.cpp (Homebrew: `brew install llama-cpp`), yaml-cpp, GTest (auto-fetched)

---

## CLI Usage

```text
Usage: oraculo_cli [command] [args]

Commands:
  sensors                    Show hardware sensors (one shot)
  sensors -w                 Watch hardware sensors (continuous)
  workflow [--parallel]      Run optimization workflow (one-shot or parallel)
  optimize                   Run automatic optimization pipeline (feedback loop)
  benchmark <model.gguf>     Profile model, export per-layer CSV
    --iterations N           Number of inference passes (default: 3)
    --csv                    Output raw CSV instead of formatted table
  model list                 List cached models
  model download <id> <file> Download model from HuggingFace
  model audit [id]           Audit cached model(s)
  help                       Show this help
```

### Examples

```bash
# Show hardware sensors
oraculo_cli sensors

# Continuous monitoring
oraculo_cli sensors -w

# Run optimization pipeline (auto-detect constraints)
oraculo_cli optimize

# Parallel agent execution
oraculo_cli workflow --parallel

# Benchmark a GGUF model
oraculo_cli benchmark models/llama-7b.Q4_K_M.gguf --iterations 5 --csv

# Model Hub operations
oraculo_cli model list
oraculo_cli model download meta-llama/Llama-3.2-3B Llama-3.2-3B.Q4_K_M.gguf
oraculo_cli model audit
```

---

## Architecture

```mermaid
graph TB
    subgraph CLI["CLI Layer"]
        CLI["main.cpp"]
        HUB_CMD["model list/download/audit"]
        BENCH_CMD["benchmark"]
    end

    subgraph Orchestrator["Orchestrator Layer"]
        ORCH["Orchestrator"]
        DE["DecisionEngine"]
        WG["WorkflowGraph"]
    end

    subgraph Agents["Agent Layer"]
        MA["MetricAgent"]
        LA["LoadingAgent"]
        IA["InferenceAgent"]
        OA["OptimizationAgent"]
    end

    subgraph Skills["Skill Layer"]
        SQ["SkillQuantization"]
        SP["SkillPruningLite"]
        SM["SkillMemoryAlloc"]
        SProf["SkillProfiling"]
    end

    subgraph Core["Core Layer"]
        MB["ModelBackend"]
        GGUF["GGUF Parser"]
        MH["ModelHub"]
        BR["BenchmarkRunner"]
        CFG["Config / Json"]
        LOG["Logger"]
    end

    subgraph Memory["Memory & Hardware Layer"]
        MM["MemoryManager"]
        HM["HardwareMonitor"]
        MS["ModelSpecs"]
        RL["ResourceLimits"]
    end

    CLI --> ORCH
    CLI --> HUB_CMD
    CLI --> BENCH_CMD

    ORCH --> DE
    ORCH --> WG
    ORCH --> Agents

    HUB_CMD --> MH
    BENCH_CMD --> BR
    BR --> MB
    BR --> GGUF

    MA --> SProf
    OA --> SQ
    OA --> SP
    OA --> SM
    LA --> MH

    Agents --> ORCH
    ORCH --> MM
    MM --> HM
    MM --> MS
    MM --> RL

    style ORCH fill:#4a90d9,color:#fff
    style DE fill:#4a90d9,color:#fff
    style WG fill:#4a90d9,color:#fff
    style MM fill:#e67e22,color:#fff
    style HM fill:#e67e22,color:#fff
    style MH fill:#27ae60,color:#fff
    style BR fill:#27ae60,color:#fff
```

---

## Module Overview

### Orchestrator (`include/orchestrator/`)

Central brain. Coordinates agent execution, monitors constraints, triggers optimizations.

| Component | Role |
|-----------|------|
| **Orchestrator** | Manages agent lifecycle, runs workflows (sequential/parallel), applies optimizations |
| **DecisionEngine** | Stateful engine with feedback loop; evaluates resource pressure, selects strategies, detects redundant cycles |
| **WorkflowGraph** | Resolves agent dependencies (DAG), detects cycles, produces execution order |

### Agents (`include/agents/`)

Autonomous components. Each holds one or more Skills.

| Agent | Priority | Role |
|-------|----------|------|
| **MetricAgent** | High | Samples model metrics (latency, memory, flops) |
| **LoadingAgent** | Critical | Loads/unloads models; integrates with ModelHub for auto-download from HuggingFace |
| **InferenceAgent** | Critical | Executes inference passes |
| **OptimizationAgent** | Normal | Proposes and applies optimization plans |

### Skills (`include/skills/`)

Atomic operations. Implement `ISkill`.

| Skill | Type | Effect |
|-------|------|--------|
| **SkillQuantization** | INT8 / FP16 | Reduces precision (4x / 2x memory); calls `llama_model_quantize()` when real path provided |
| **SkillPruningLite** | PruningLite | Magnitude-based weight pruning (~30%) |
| **SkillMemoryAlloc** | MemoryCompact | Memory pool defragmentation |
| **SkillProfiling** | None | Collects latency/memory profile samples |

### Core (`include/core/`)

| Component | Role |
|-----------|------|
| **ModelBackend** | Abstract interface for model engines; CpuBackend (GGUF metadata), LlamaBackend (llama.cpp with GPU offloading, sampling, KV-cache) |
| **GGUF Parser** | Minimal header reader: architecture, params, block count, context length, precision |
| **ModelHub** | Cache at `~/.cache/oraculo/models/` with JSON index; HuggingFace download via curl; SHA256 verification (CommonCrypto/OpenSSL); trusted-sources audit |
| **BenchmarkRunner** | Per-layer profiling: reads GGUF header, runs N inference passes, estimates layer breakdown, exports CSV |
| **Config / Json** | Bundled JSON parser (no deps); YAML support optional via yaml-cpp |
| **Logger** | Header-only; levels DEBUG/INFO/WARN/ERROR; timestamp + file:line |

### Memory & Hardware (`include/memory/`)

| Component | Role |
|-----------|------|
| **MemoryManager** | Allocation tracking, safety limits (5% of total RAM, 64–512 MB clamp), optimization suggestions |
| **HardwareMonitor** | macOS (sysctl, Mach host_statistics, IOKit GPU), Linux (/proc/meminfo, /proc/stat, NVML) |
| **ModelSpecs** | Per-layer sizes, precision conversions |
| **ResourceLimits** | Safety margins, swap policies |

---

## Directory Structure

```
oraculo/
├── CMakeLists.txt                  # C++20, CMake 3.20+
├── README.md
├── ROADMAP.md
├── LICENSE
├── .gitignore
├── .clang-format
├── cmake/
│   └── Dependencies.cmake          # llama.cpp, yaml-cpp, GTest auto-fetch
├── include/
│   ├── core/
│   │   ├── Types.hpp               # Enums, structs, WorkflowSpec
│   │   ├── Config.hpp              # ProjectConfig, loaders
│   │   ├── Error.hpp               # Error codes
│   │   ├── Json.hpp                # Bundled JSON parser + serializer
│   │   ├── Logger.hpp              # Header-only logger
│   │   ├── ModelBackend.hpp        # Backend interface, GGUFFile, read_gguf_header()
│   │   ├── ModelHub.hpp            # Cache, download, SHA256, audit
│   │   ├── BenchmarkRunner.hpp     # Per-layer profiling + CSV export
│   │   └── QuantizationHelper.hpp  # llama_model_quantize() wrapper
│   ├── agents/
│   │   ├── Agent.hpp               # Abstract base + OrchestrationContext
│   │   ├── MetricAgent.hpp
│   │   ├── InferenceAgent.hpp
│   │   ├── OptimizationAgent.hpp
│   │   └── LoadingAgent.hpp
│   ├── skills/
│   │   ├── ISkill.hpp              # Skill interface
│   │   ├── SkillQuantization.hpp
│   │   ├── SkillPruningLite.hpp
│   │   ├── SkillMemoryAlloc.hpp
│   │   └── SkillProfiling.hpp
│   ├── orchestrator/
│   │   ├── Orchestrator.hpp
│   │   ├── DecisionEngine.hpp
│   │   └── WorkflowGraph.hpp
│   └── memory/
│       ├── MemoryManager.hpp
│       ├── HardwareMonitor.hpp
│       ├── ModelSpecs.hpp
│       └── ResourceLimits.hpp
├── src/
│   ├── main.cpp                    # CLI entry point
│   ├── core/                       # Config, ModelBackend, ModelHub, BenchmarkRunner, etc.
│   ├── agents/
│   ├── skills/
│   ├── orchestrator/
│   └── memory/
├── tests/
│   ├── CMakeLists.txt
│   ├── test_agent.cpp              # 5 tests
│   ├── test_skill.cpp              # 6 tests
│   ├── test_orchestrator.cpp       # 7 tests
│   ├── test_memory.cpp             # 8 tests
│   └── test_modelhub.cpp           # 37 tests
├── config/
│   ├── default_config.json
│   └── model_limits.yaml
└── docs/
    └── architecture.md
```

**66 unit tests total** — 16 test suites, all passing.

---

## CMake Options

| Option | Default | Description |
|--------|---------|-------------|
| `ORACULO_BUILD_TESTS` | ON | Build test suite |
| `ORACULO_ENABLE_OPENMP` | OFF | Enable OpenMP parallelization |
| `ORACULO_ENABLE_CUDA` | OFF | Enable CUDA + NVML support |

---

## Building with llama.cpp

```bash
brew install llama-cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Oraculo auto-detects llama.cpp via pkg-config. When present, `LlamaBackend` is compiled with GPU offloading (Metal on Apple Silicon) and real quantization support.

---

## Running Tests

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DORACULO_BUILD_TESTS=ON
cmake --build build
ctest --test-dir build --output-on-failure
# or directly:
./build/test_oraculo
```

---

## Extending Oraculo

### Adding a New Skill

```cpp
class SkillMyCustom : public ISkill {
    std::string name() const override { return "MyCustom"; }
    SkillResult execute(const SkillContext& ctx) override { /* ... */ }
    MemoryBytes estimatedMemoryRequirement() const override { return 128_MB; }
    bool isCompatibleWith(const ResourceSnapshot& res) const override { return true; }
    OptimizationType optimizationType() const override {
        return OptimizationType::LayerFusion;
    }
};
```

### Adding a New Agent

```cpp
class CustomAgent : public Agent {
    CustomAgent() : Agent("CustomAgent", AgentPriority::Normal) {}
    void execute(OrchestrationContext& ctx) override { /* ... */ }
};
```

---

## License

MIT
