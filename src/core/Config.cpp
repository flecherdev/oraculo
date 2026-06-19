#include "core/Config.hpp"
#include "core/Json.hpp"
#include "core/Logger.hpp"

#ifdef ORACULO_HAS_YAML
#include <yaml-cpp/yaml.h>
#endif

namespace oraculo {

ProjectConfig default_config() {
    ProjectConfig cfg;
    cfg.model_path = "models/default.gguf";
    cfg.model_format = "gguf";
    cfg.orchestrator.policy = "balanced";
    cfg.orchestrator.resource_poll_interval_ms = 500.0;
    cfg.orchestrator.enable_auto_optimization = true;
    cfg.orchestrator.min_resource_score = 0.3;
    cfg.memory.safety_margin_bytes = 256ULL * 1024 * 1024;
    cfg.memory.vram_reserve_ratio = 0.1;
    cfg.memory.enable_swap_fallback = false;
    cfg.memory.monitored_devices = {"cpu"};
    return cfg;
}

static void merge_config(ProjectConfig& cfg, const json::Value& root) {
    if (!root.is_object()) return;

    auto get_str = [&](const std::string& key) -> std::string {
        auto v = root[key];
        return v.is_string() ? v.as_string() : "";
    };

    auto get_int = [&](const std::string& key) -> int64_t {
        auto v = root[key];
        return v.is_int() ? v.as_int() : 0;
    };

    auto get_dbl = [&](const std::string& key) -> double {
        auto v = root[key];
        return v.is_float() ? v.as_float()
             : v.is_int()  ? static_cast<double>(v.as_int()) : 0.0;
    };

    auto get_bool = [&](const std::string& key, bool def) -> bool {
        auto v = root[key];
        return v.is_bool() ? v.as_bool() : def;
    };

    // model section
    auto model = root["model"];
    if (model.is_object()) {
        if (model["path"].is_string())  cfg.model_path = model["path"].as_string();
        if (model["format"].is_string()) cfg.model_format = model["format"].as_string();
    }

    // orchestrator section
    auto orch = root["orchestrator"];
    if (orch.is_object()) {
        if (orch["policy"].is_string()) cfg.orchestrator.policy = orch["policy"].as_string();
        if (orch["resource_poll_interval_ms"].is_float())
            cfg.orchestrator.resource_poll_interval_ms = orch["resource_poll_interval_ms"].as_float();
        else if (orch["resource_poll_interval_ms"].is_int())
            cfg.orchestrator.resource_poll_interval_ms = static_cast<double>(orch["resource_poll_interval_ms"].as_int());
        cfg.orchestrator.enable_auto_optimization = get_bool("enable_auto_optimization", true);
        if (orch["min_resource_score"].is_float())
            cfg.orchestrator.min_resource_score = orch["min_resource_score"].as_float();

        auto agents = orch["agents"];
        if (agents.is_array()) {
            for (size_t i = 0; i < agents.size(); ++i) {
                auto a = agents[i];
                if (!a.is_object()) continue;
                AgentConfig ac;
                ac.name = a["name"].as_string();
                if (a["priority"].is_string()) {
                    auto p = a["priority"].as_string();
                    if (p == "Low")      ac.priority = AgentPriority::Low;
                    else if (p == "Normal") ac.priority = AgentPriority::Normal;
                    else if (p == "High")   ac.priority = AgentPriority::High;
                    else if (p == "Critical") ac.priority = AgentPriority::Critical;
                }
                ac.enabled = get_bool("enabled", true);
                auto skills = a["skills"];
                if (skills.is_array()) {
                    for (size_t j = 0; j < skills.size(); ++j) {
                        if (skills[j].is_string())
                            ac.skills.push_back(skills[j].as_string());
                    }
                }
                cfg.orchestrator.agents.push_back(ac);
            }
        }
    }

    // memory section
    auto mem = root["memory"];
    if (mem.is_object()) {
        if (mem["safety_margin_bytes"].is_int())
            cfg.memory.safety_margin_bytes = static_cast<MemoryBytes>(mem["safety_margin_bytes"].as_int());
        if (mem["vram_reserve_ratio"].is_float())
            cfg.memory.vram_reserve_ratio = mem["vram_reserve_ratio"].as_float();
        cfg.memory.enable_swap_fallback = get_bool("enable_swap_fallback", false);
        auto devices = mem["monitored_devices"];
        if (devices.is_array()) {
            cfg.memory.monitored_devices.clear();
            for (size_t i = 0; i < devices.size(); ++i) {
                if (devices[i].is_string())
                    cfg.memory.monitored_devices.push_back(devices[i].as_string());
            }
        }
    }
}

static bool has_extension(const std::string& path, const std::string& ext) {
    if (path.size() < ext.size()) return false;
    return path.compare(path.size() - ext.size(), ext.size(), ext) == 0;
}

static json::Value yaml_to_json(const std::string& path) {
#ifdef ORACULO_HAS_YAML
    try {
        YAML::Node doc = YAML::LoadFile(path);
        // Convert the YAML to our JSON format via a simple recursive approach
        // For simplicity, we serialize to a string and re-parse
        std::string json_str;
        auto emit = [&](const YAML::Node& node, int indent) -> void {
            if (node.IsScalar()) {
                if (node.Tag() == "!") {
                    json_str += '"' + node.as<std::string>() + '"';
                } else {
                    // Try int first, then float, then string
                    int ival;
                    if (node.as<int>(&ival)) {
                        json_str += std::to_string(ival);
                    } else {
                        double dval;
                        if (node.as<double>(&dval)) {
                            json_str += std::to_string(dval);
                        } else {
                            json_str += '"' + node.as<std::string>() + '"';
                        }
                    }
                }
            } else if (node.IsSequence()) {
                json_str += '[';
                for (size_t i = 0; i < node.size(); ++i) {
                    if (i > 0) json_str += ',';
                    emit(node[i], indent + 1);
                }
                json_str += ']';
            } else if (node.IsMap()) {
                json_str += '{';
                bool first = true;
                for (auto it = node.begin(); it != node.end(); ++it) {
                    if (!first) json_str += ',';
                    first = false;
                    json_str += '"' + it->first.as<std::string>() + '"' + ':';
                    emit(it->second, indent + 1);
                }
                json_str += '}';
            } else {
                json_str += "null";
            }
        };
        emit(doc, 0);
        return json::parse(json_str);
    } catch (const std::exception& e) {
        LOG_WARN("YAML parse failed for %s: %s", path.c_str(), e.what());
        return json::Value();
    }
#else
    (void)path;
    LOG_WARN("YAML support not compiled (install yaml-cpp and rebuild)");
    return json::Value();
#endif
}

ProjectConfig load_config(const std::string& path) {
    auto cfg = default_config();

    json::Value root;
    if (has_extension(path, ".yaml") || has_extension(path, ".yml")) {
        root = yaml_to_json(path);
    } else {
        root = json::parse_file(path);
    }

    if (root.is_null()) return cfg;

    merge_config(cfg, root);
    return cfg;
}

} // namespace oraculo
