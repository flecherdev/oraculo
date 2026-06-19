#include "agents/InferenceAgent.hpp"

namespace oraculo {

InferenceAgent::InferenceAgent()
    : Agent("InferenceAgent", AgentPriority::Critical) {}

void InferenceAgent::execute(OrchestrationContext& ctx) {
    status_.store(AgentStatus::Running);
    auto result = runInferencePass(ctx);
    if (result.success) {
        ctx.metrics = result.metrics_delta;
        ctx.skill_results["inference_pass"] = result;
    }
    status_.store(AgentStatus::Completed);
}

ResourceScore InferenceAgent::evaluateResourceFit(const ResourceSnapshot& resources) const {
    ResourceScore score = Agent::evaluateResourceFit(resources);
    if (resources.cpu_cores_available < 2) score *= 0.3;
    return score;
}

void InferenceAgent::setBatchSize(size_t batch_size) {
    batch_size_ = batch_size;
}

SkillResult InferenceAgent::runInferencePass(const OrchestrationContext& ctx) {
    SkillResult result;
    result.success = true;
    result.metrics_delta = ctx.metrics;
    return result;
}

} // namespace oraculo
