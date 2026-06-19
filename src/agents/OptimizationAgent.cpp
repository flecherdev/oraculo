#include "agents/OptimizationAgent.hpp"
#include <algorithm>
#include <cmath>

namespace oraculo {

OptimizationAgent::OptimizationAgent()
    : Agent("OptimizationAgent", AgentPriority::Normal) {}

void OptimizationAgent::execute(OrchestrationContext& ctx) {
    status_.store(AgentStatus::Running);

    auto plan = proposePlan(ctx.metrics, ctx.resources);
    if (plan.type != OptimizationType::None) {
        for (auto& skill : skills_) {
            if (skill->optimizationType() == plan.type) {
                auto result = executeSkill(*skill, ctx);
                ctx.skill_results[skill->name()] = result;
            }
        }
    }

    status_.store(AgentStatus::Completed);
}

ResourceScore OptimizationAgent::evaluateResourceFit(const ResourceSnapshot& resources) const {
    if (resources.ram_usage_ratio() > 0.7) return 1.0;
    if (resources.vram_usage_ratio() > 0.7 && resources.vram_total > 0) return 1.0;
    return 0.5;
}

OptimizationPlan OptimizationAgent::proposePlan(
    const ModelMetrics& metrics, const ResourceSnapshot& resources) const
{
    auto candidates = generateCandidates(metrics);
    return selectBestPlan(candidates, resources);
}

std::vector<OptimizationPlan> OptimizationAgent::generateCandidates(
    const ModelMetrics& metrics) const
{
    std::vector<OptimizationPlan> candidates;

    OptimizationPlan q_plan;
    q_plan.type = OptimizationType::QuantizationINT8;
    q_plan.expected_memory_reduction_ratio = 0.75;
    q_plan.expected_accuracy_impact = 0.02;
    q_plan.requires_model_reload = true;
    candidates.push_back(q_plan);

    OptimizationPlan p_plan;
    p_plan.type = OptimizationType::PruningLite;
    p_plan.expected_memory_reduction_ratio = 0.3;
    p_plan.expected_accuracy_impact = 0.05;
    p_plan.requires_model_reload = true;
    candidates.push_back(p_plan);

    OptimizationPlan m_plan;
    m_plan.type = OptimizationType::MemoryCompact;
    m_plan.expected_memory_reduction_ratio = 0.1;
    m_plan.expected_accuracy_impact = 0.0;
    m_plan.requires_model_reload = false;
    candidates.push_back(m_plan);

    return candidates;
}

OptimizationPlan OptimizationAgent::selectBestPlan(
    const std::vector<OptimizationPlan>& candidates,
    const ResourceSnapshot& resources) const
{
    double best_score = -1.0;
    OptimizationPlan best;

    for (const auto& plan : candidates) {
        double score = scorePlan(plan, resources);
        if (score > best_score) {
            best_score = score;
            best = plan;
        }
    }

    return best;
}

double OptimizationAgent::scorePlan(
    const OptimizationPlan& plan, const ResourceSnapshot& resources) const
{
    double urgency = 0.0;
    if (resources.ram_usage_ratio() > 0.9) urgency = 1.0;
    else if (resources.ram_usage_ratio() > 0.75) urgency = 0.5;

    return plan.expected_memory_reduction_ratio * urgency
         - plan.expected_accuracy_impact * (1.0 - urgency);
}

} // namespace oraculo
