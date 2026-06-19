#pragma once

#include "Agent.hpp"

namespace oraculo {

class MetricAgent : public Agent {
public:
    MetricAgent();

    void execute(OrchestrationContext& ctx) override;
    ResourceScore evaluateResourceFit(const ResourceSnapshot& resources) const override;

    ModelMetrics lastMetrics() const { return cached_metrics_; }

private:
    ModelMetrics cached_metrics_;

    ModelMetrics sampleCPUMetrics();
    ModelMetrics sampleGPUMetrics();
};

} // namespace oraculo
