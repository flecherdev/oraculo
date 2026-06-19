#pragma once

#include <string>
#include <unordered_map>
#include <vector>
#include "Types.hpp"

namespace oraculo {

struct AgentConfig {
    std::string name;
    AgentPriority priority{AgentPriority::Normal};
    bool enabled{true};
    std::vector<std::string> skills;
    std::unordered_map<std::string, std::string> parameters;
};

struct OrchestratorConfig {
    std::string policy{"balanced"};
    double resource_poll_interval_ms{500.0};
    bool enable_auto_optimization{true};
    ResourceScore min_resource_score{0.3};
    std::vector<AgentConfig> agents;
};

struct MemoryConfig {
    MemoryBytes safety_margin_bytes{256ULL * 1024 * 1024};
    double vram_reserve_ratio{0.1};
    bool enable_swap_fallback{false};
    std::vector<std::string> monitored_devices{"cpu"};
};

struct ProjectConfig {
    std::string model_path;
    std::string model_format{"gguf"};
    OrchestratorConfig orchestrator;
    MemoryConfig memory;
    std::unordered_map<std::string, std::string> custom;
};

ProjectConfig load_config(const std::string& path);
ProjectConfig default_config();

} // namespace oraculo
