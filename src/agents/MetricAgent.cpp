#include "agents/MetricAgent.hpp"

namespace oraculo {

MetricAgent::MetricAgent()
    : Agent("MetricAgent", AgentPriority::High) {}

void MetricAgent::execute(OrchestrationContext& ctx) {
    status_.store(AgentStatus::Running);

    ModelMetrics metrics;
    metrics.model_name = "unknown";

    for (auto& skill : skills_) {
        auto result = executeSkill(*skill, ctx);
        if (result.success) {
            metrics.inference_latency_ms = result.metrics_delta.inference_latency_ms;
            metrics.inference_memory_peak = result.metrics_delta.inference_memory_peak;
        }
    }

    if (ctx.resources.primary_device == DeviceType::CUDA) {
        metrics = sampleGPUMetrics();
    } else {
        metrics = sampleCPUMetrics();
    }

    cached_metrics_ = metrics;
    ctx.metrics = metrics;
    status_.store(AgentStatus::Completed);
}

ResourceScore MetricAgent::evaluateResourceFit(const ResourceSnapshot& resources) const {
    return 1.0; // Always needed
}

ModelMetrics MetricAgent::sampleCPUMetrics() {
    ModelMetrics m;
    m.inference_latency_ms = 0.0;
    m.inference_memory_peak = 0;
    m.inference_flops = 0.0f;
    return m;
}

ModelMetrics MetricAgent::sampleGPUMetrics() {
    ModelMetrics m;
    m.inference_latency_ms = 0.0;
    m.inference_memory_peak = 0;
    m.inference_flops = 0.0f;
    return m;
}

} // namespace oraculo
