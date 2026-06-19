#include "agents/Agent.hpp"
#include <algorithm>

namespace oraculo {

Agent::Agent(std::string name, AgentPriority priority)
    : name_(std::move(name)), priority_(priority) {}

void Agent::halt() {
    status_.store(AgentStatus::Halted);
}

ResourceScore Agent::evaluateResourceFit(const ResourceSnapshot& resources) const {
    ResourceScore score = 1.0;
    if (resources.ram_usage_ratio() > 0.9) score *= 0.5;
    if (resources.vram_usage_ratio() > 0.9 && resources.vram_total > 0) score *= 0.5;
    return score;
}

void Agent::attachSkill(SkillPtr skill) {
    skills_.push_back(std::move(skill));
}

SkillPtr Agent::detachSkill(const std::string& skill_name) {
    auto it = std::find_if(skills_.begin(), skills_.end(),
        [&](const SkillPtr& s) { return s->name() == skill_name; });
    if (it != skills_.end()) {
        SkillPtr ptr = std::move(*it);
        skills_.erase(it);
        return ptr;
    }
    return nullptr;
}

ISkill* Agent::getSkill(const std::string& skill_name) const {
    for (auto& s : skills_) {
        if (s->name() == skill_name) return s.get();
    }
    return nullptr;
}

SkillResult Agent::executeSkill(ISkill& skill, const OrchestrationContext& ctx) {
    SkillContext sctx;
    sctx.current_metrics = ctx.metrics;
    sctx.current_resources = ctx.resources;
    sctx.parameters["model_path"] = ctx.model_path;
    if (ctx.skill_results.count("load_model")) {
        sctx.parameters["model_loaded_size"] = std::to_string(ctx.metrics.model_size_bytes);
    }
    return skill.execute(sctx);
}

} // namespace oraculo
