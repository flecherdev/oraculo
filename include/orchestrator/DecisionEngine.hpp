#pragma once

#include <vector>
#include <string>
#include "core/Types.hpp"

namespace oraculo {

struct Decision {
    OptimizationType action{OptimizationType::None};
    std::string target_agent;
    double confidence{0.0};
    std::string rationale;
};

struct OptimizationRecord {
    OptimizationType type{OptimizationType::None};
    std::string model_name;
    int n_gpu_layers{-1};
    double expected_memory_reduction{0.0};
    double actual_memory_reduction{0.0};
    double expected_accuracy_impact{0.0};
    double actual_accuracy_impact{0.0};
    double inference_latency_before_ms{0.0};
    double inference_latency_after_ms{0.0};
    bool success{false};
    TimestampSec timestamp{0.0};
    std::string detail;
};

class DecisionEngine {
public:
    DecisionEngine();

    Decision decide(const ResourceSnapshot& resources,
                    const ModelMetrics& metrics);

    std::vector<Decision> evaluateConstraints(const ResourceSnapshot& resources,
                                               const ModelMetrics& metrics);

    OptimizationPlan buildPlan(const Decision& decision,
                                const ModelMetrics& metrics);

    void recordOutcome(const OptimizationPlan& plan,
                       const ResourceSnapshot& resources_before,
                       const ResourceSnapshot& resources_after,
                       const ModelMetrics& metrics_before,
                       const ModelMetrics& metrics_after);

    void setThreshold(ResourceScore threshold);
    ResourceScore threshold() const { return min_resource_score_; }

    const std::vector<OptimizationRecord>& history() const { return history_; }
    void clearHistory() { history_.clear(); }

private:
    ResourceScore min_resource_score_{0.3};
    std::vector<OptimizationRecord> history_;

    bool isMemoryConstrained(const ResourceSnapshot& resources) const;
    bool isComputeConstrained(const ResourceSnapshot& resources) const;
    OptimizationType selectOptimization(const ResourceSnapshot& resources,
                                         const ModelMetrics& metrics);
    double computeUrgency(const ResourceSnapshot& resources) const;

    bool isRedundant(const OptimizationType& type, const std::string& model_name) const;
    double adaptiveMemoryReduction(OptimizationType type) const;
    double adaptiveAccuracyImpact(OptimizationType type) const;

    static constexpr double kHighMemThreshold{0.85};
    static constexpr double kCriticalMemThreshold{0.95};
    static constexpr double kHighComputeThreshold{0.80};
};

} // namespace oraculo
