#pragma once

#include "Agent.hpp"
#include "core/ModelHub.hpp"

namespace oraculo {

class LoadingAgent : public Agent {
public:
    LoadingAgent();

    void execute(OrchestrationContext& ctx) override;
    ResourceScore evaluateResourceFit(const ResourceSnapshot& resources) const override;

    bool isModelLoaded() const { return model_loaded_; }
    MemoryBytes loadedModelSize() const { return loaded_size_; }

    // Local file path
    void setModelPath(const std::string& path);
    // HuggingFace model ID (e.g. "meta-llama/Llama-3.2-3B") + filename
    void setModelId(const std::string& model_id, const std::string& filename);
    void setOffloadLayers(size_t num_layers);

private:
    std::string model_path_;
    std::string model_id_;
    std::string model_filename_;
    bool model_loaded_{false};
    MemoryBytes loaded_size_{0};
    size_t offload_layers_{0};
    ModelHub hub_;

    SkillResult loadModel(OrchestrationContext& ctx);
    SkillResult unloadModel();
    SkillResult validateModelCompatibility(const ResourceSnapshot& resources) const;
    SkillResult resolveFromHub(OrchestrationContext& ctx);
};

} // namespace oraculo
