#pragma once

#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>
#include <chrono>

namespace oraculo {

using MemoryBytes = uint64_t;
using ComputeUnits = float;
using ModelLayerIndex = uint32_t;
using ResourceScore = double;
using TimestampSec = double;

enum class DeviceType {
    CPU,
    CUDA,
    Metal,
    OpenCL,
    Unknown
};

enum class OptimizationType {
    QuantizationINT8,
    QuantizationFP16,
    PruningLite,
    MemoryCompact,
    LayerFusion,
    LayerOffload,
    None
};

enum class AgentStatus {
    Idle,
    Running,
    Completed,
    Failed,
    Blocked,
    Halted
};

enum class AgentPriority {
    Low = 0,
    Normal = 1,
    High = 2,
    Critical = 3
};

enum class MetricType {
    Memory,
    Latency,
    Throughput,
    Accuracy,
    Compute
};

struct ResourceSnapshot {
    MemoryBytes ram_available{0};
    MemoryBytes ram_total{0};
    MemoryBytes vram_available{0};
    MemoryBytes vram_total{0};
    ComputeUnits cpu_utilization{0.0f};
    ComputeUnits gpu_utilization{0.0f};
    uint32_t cpu_cores_available{0};
    DeviceType primary_device{DeviceType::CPU};
    TimestampSec timestamp_sec{0.0};

    double ram_usage_ratio() const {
        return ram_total > 0
            ? 1.0 - static_cast<double>(ram_available) / static_cast<double>(ram_total)
            : 0.0;
    }

    double vram_usage_ratio() const {
        return vram_total > 0
            ? 1.0 - static_cast<double>(vram_available) / static_cast<double>(vram_total)
            : 0.0;
    }
};

struct ModelMetrics {
    size_t parameter_count{0};
    size_t layer_count{0};
    MemoryBytes model_size_bytes{0};
    MemoryBytes inference_memory_peak{0};
    ComputeUnits inference_flops{0.0f};
    double inference_latency_ms{0.0};
    double accuracy_score{0.0};
    std::string model_name;
    std::string model_version;
};

struct OptimizationPlan {
    OptimizationType type{OptimizationType::None};
    std::string target_layer;
    double expected_memory_reduction_ratio{0.0};
    double expected_latency_impact{0.0};
    double expected_accuracy_impact{0.0};
    MemoryBytes freed_bytes{0};
    bool requires_model_reload{false};
    int n_gpu_layers{-1}; // for LayerOffload: -1 = all, 0 = CPU, >0 = specific count
};

struct WorkflowSpec {
    std::vector<std::string> agent_sequence;
    std::vector<OptimizationType> optimizations;
    bool continuous_monitoring{false};
    bool parallel_execution{false};
    double monitor_interval_ms{1000.0};
    ResourceScore min_acceptable_score{0.5};
};

struct SkillResult {
    bool success{false};
    std::string message;
    ModelMetrics metrics_delta;
    std::chrono::milliseconds duration{0};
};

struct SkillContext {
    ModelMetrics current_metrics;
    ResourceSnapshot current_resources;
    OptimizationPlan active_plan;
    std::unordered_map<std::string, std::string> parameters;
};

} // namespace oraculo
