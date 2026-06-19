#include "agents/LoadingAgent.hpp"
#include "core/Logger.hpp"

namespace oraculo {

LoadingAgent::LoadingAgent()
    : Agent("LoadingAgent", AgentPriority::Critical) {}

void LoadingAgent::execute(OrchestrationContext& ctx) {
    status_.store(AgentStatus::Running);

    auto compat = validateModelCompatibility(ctx.resources);
    if (!compat.success) {
        status_.store(AgentStatus::Failed);
        return;
    }

    // Resolve HF model via ModelHub if model_id is set
    if (!model_id_.empty()) {
        auto hub_result = resolveFromHub(ctx);
        if (!hub_result.success) {
            LOG_ERROR("ModelHub resolution failed: %s", hub_result.message.c_str());
            status_.store(AgentStatus::Failed);
            return;
        }
    }

    if (model_loaded_) {
        unloadModel();
    }

    auto result = loadModel(ctx);
    if (result.success) {
        ctx.metrics = result.metrics_delta;
        ctx.skill_results["load_model"] = result;
    }

    status_.store(model_loaded_ ? AgentStatus::Completed : AgentStatus::Failed);
}

ResourceScore LoadingAgent::evaluateResourceFit(const ResourceSnapshot& resources) const {
    ResourceScore score = Agent::evaluateResourceFit(resources);
    if (resources.ram_available < 1024ULL * 1024 * 1024) score *= 0.2;
    return score;
}

void LoadingAgent::setModelPath(const std::string& path) {
    model_path_ = path;
    model_id_.clear();
    model_filename_.clear();
}

void LoadingAgent::setModelId(const std::string& model_id, const std::string& filename) {
    model_id_ = model_id;
    model_filename_ = filename;
    model_path_.clear();
}

void LoadingAgent::setOffloadLayers(size_t num_layers) {
    offload_layers_ = num_layers;
}

SkillResult LoadingAgent::loadModel(OrchestrationContext& ctx) {
    SkillResult result;
    ctx.model_path = model_path_;
    loaded_size_ = ctx.metrics.model_size_bytes;
    model_loaded_ = true;
    result.success = true;
    result.message = "Model loaded: " + model_path_;
    return result;
}

SkillResult LoadingAgent::unloadModel() {
    SkillResult result;
    loaded_size_ = 0;
    model_loaded_ = false;
    result.success = true;
    result.message = "Model unloaded";
    return result;
}

SkillResult LoadingAgent::validateModelCompatibility(const ResourceSnapshot& resources) const {
    SkillResult result;
    result.success = true;
    return result;
}

SkillResult LoadingAgent::resolveFromHub(OrchestrationContext& ctx) {
    SkillResult result;

    // Check if already cached
    auto* entry = hub_.find(model_id_);
    std::string resolved_path;

    if (entry && entry->verified) {
        resolved_path = entry->cache_path;
        LOG_INFO("Using cached model: %s", resolved_path.c_str());
    } else {
        // Download from HuggingFace
        LOG_INFO("Downloading model from HuggingFace: %s/%s",
                 model_id_.c_str(), model_filename_.c_str());
        if (!hub_.download(model_id_, model_filename_)) {
            result.success = false;
            result.message = "Failed to download model: " + model_id_ + "/" + model_filename_;
            return result;
        }
        resolved_path = hub_.getPath(model_id_, model_filename_);
    }

    model_path_ = resolved_path;
    ctx.model_path = resolved_path;
    result.success = true;
    result.message = "Model resolved via Hub: " + resolved_path;
    return result;
}

} // namespace oraculo
