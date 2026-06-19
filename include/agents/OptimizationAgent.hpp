#pragma once

#include "Agent.hpp"

namespace oraculo {

class OptimizationAgent : public Agent {
public:
    OptimizationAgent();

    void execute(OrchestrationContext& ctx) override;
    ResourceScore evaluateResourceFit(const ResourceSnapshot& resources) const override;

    OptimizationPlan proposePlan(const ModelMetrics& metrics,
                                  const ResourceSnapshot& resources) const;

private:
    std::vector<OptimizationPlan> generateCandidates(const ModelMetrics& metrics) const;
    OptimizationPlan selectBestPlan(const std::vector<OptimizationPlan>& candidates,
                                     const ResourceSnapshot& resources) const;
    double scorePlan(const OptimizationPlan& plan, const ResourceSnapshot& resources) const;
};

} // namespace oraculo
