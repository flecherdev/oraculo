#include "orchestrator/DecisionEngine.hpp"
#include "core/Logger.hpp"
#include <algorithm>
#include <cmath>

namespace oraculo {

DecisionEngine::DecisionEngine() {
    LOG_INFO("DecisionEngine initialized (adaptive, history-based)");
}

Decision DecisionEngine::decide(const ResourceSnapshot& resources,
                                 const ModelMetrics& metrics)
{
    Decision d;

    if (isMemoryConstrained(resources)) {
        d.action = selectOptimization(resources, metrics);

        // Cycle prevention: if this optimization was tried and failed, try next
        if (isRedundant(d.action, metrics.model_name)) {
            LOG_INFO("Skipping %s — already tried and ineffective on this model",
                     d.action == OptimizationType::QuantizationINT8 ? "QuantINT8" :
                     d.action == OptimizationType::QuantizationFP16 ? "QuantFP16" :
                     d.action == OptimizationType::MemoryCompact ? "MemCompact" :
                     d.action == OptimizationType::PruningLite ? "Pruning" :
                     d.action == OptimizationType::LayerOffload ? "LayerOffload" : "None");
            return d; // returns the decision but with no action taken effectively
        }

        d.confidence = computeUrgency(resources);
        d.rationale = "Memory constrained: "
                      + std::to_string(static_cast<int>(resources.ram_usage_ratio() * 100))
                      + "% RAM used";
        LOG_INFO("Decision: %s (urgency=%.2f, rationale=%s)",
                 d.action == OptimizationType::QuantizationINT8 ? "QuantINT8" :
                 d.action == OptimizationType::QuantizationFP16 ? "QuantFP16" :
                 d.action == OptimizationType::MemoryCompact ? "MemCompact" :
                 d.action == OptimizationType::PruningLite ? "Pruning" :
                 d.action == OptimizationType::LayerOffload ? "LayerOffload" : "None",
                 d.confidence, d.rationale.c_str());
    } else if (isComputeConstrained(resources)) {
        d.action = OptimizationType::PruningLite;
        d.confidence = 0.5;
        d.rationale = "Compute constrained: CPU "
                      + std::to_string(static_cast<int>(resources.cpu_utilization * 100))
                      + "% GPU "
                      + std::to_string(static_cast<int>(resources.gpu_utilization * 100))
                      + "%";
        LOG_INFO("Decision: PruningLite (compute constrained: CPU %.1f%% GPU %.1f%%)",
                 resources.cpu_utilization * 100, resources.gpu_utilization * 100);
    }

    return d;
}

std::vector<Decision> DecisionEngine::evaluateConstraints(
    const ResourceSnapshot& resources, const ModelMetrics& metrics)
{
    std::vector<Decision> decisions;

    // Propose GPU offloading if GPU is available but idle
    if (resources.gpu_utilization == 0.0f && resources.vram_total > 0
        && metrics.layer_count > 0
        && !isRedundant(OptimizationType::LayerOffload, metrics.model_name)) {
        Decision d;
        d.action = OptimizationType::LayerOffload;
        d.confidence = 0.6;
        d.rationale = "GPU available — offload layers for faster inference";
        decisions.push_back(d);
    }

    if (isMemoryConstrained(resources)
        && !isRedundant(OptimizationType::QuantizationINT8, metrics.model_name)) {
        Decision d;
        d.action = OptimizationType::QuantizationINT8;
        d.confidence = computeUrgency(resources);
        d.rationale = "Memory threshold exceeded";
        decisions.push_back(d);
    }

    return decisions;
}

OptimizationPlan DecisionEngine::buildPlan(const Decision& decision,
                                            const ModelMetrics& metrics)
{
    OptimizationPlan plan;
    plan.type = decision.action;

    switch (decision.action) {
        case OptimizationType::QuantizationINT8:
            plan.expected_memory_reduction_ratio = adaptiveMemoryReduction(OptimizationType::QuantizationINT8);
            plan.expected_accuracy_impact = adaptiveAccuracyImpact(OptimizationType::QuantizationINT8);
            plan.requires_model_reload = true;
            break;
        case OptimizationType::QuantizationFP16:
            plan.expected_memory_reduction_ratio = adaptiveMemoryReduction(OptimizationType::QuantizationFP16);
            plan.expected_accuracy_impact = adaptiveAccuracyImpact(OptimizationType::QuantizationFP16);
            plan.requires_model_reload = true;
            break;
        case OptimizationType::PruningLite:
            plan.expected_memory_reduction_ratio = adaptiveMemoryReduction(OptimizationType::PruningLite);
            plan.expected_accuracy_impact = 0.05;
            plan.requires_model_reload = true;
            break;
        case OptimizationType::MemoryCompact:
            plan.expected_memory_reduction_ratio = adaptiveMemoryReduction(OptimizationType::MemoryCompact);
            plan.expected_accuracy_impact = 0.0;
            plan.requires_model_reload = false;
            break;
        case OptimizationType::LayerOffload:
            plan.expected_memory_reduction_ratio = 0.0;
            plan.expected_latency_impact = -0.3;
            plan.expected_accuracy_impact = 0.0;
            plan.requires_model_reload = true;
            plan.n_gpu_layers = -1;
            break;
        default:
            break;
    }

    plan.freed_bytes = static_cast<MemoryBytes>(
        static_cast<double>(metrics.model_size_bytes)
        * plan.expected_memory_reduction_ratio);

    return plan;
}

void DecisionEngine::recordOutcome(const OptimizationPlan& plan,
                                    const ResourceSnapshot& resources_before,
                                    const ResourceSnapshot& resources_after,
                                    const ModelMetrics& metrics_before,
                                    const ModelMetrics& metrics_after)
{
    if (plan.type == OptimizationType::None) return;

    OptimizationRecord rec;
    rec.type = plan.type;
    rec.model_name = metrics_before.model_name;
    rec.n_gpu_layers = plan.n_gpu_layers;
    rec.expected_memory_reduction = plan.expected_memory_reduction_ratio;
    rec.expected_accuracy_impact = plan.expected_accuracy_impact;
    rec.inference_latency_before_ms = metrics_before.inference_latency_ms;
    rec.inference_latency_after_ms = metrics_after.inference_latency_ms;
    rec.timestamp = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    // Calculate actual memory reduction from model size change
    if (metrics_before.model_size_bytes > 0) {
        double actual = 1.0 - static_cast<double>(metrics_after.model_size_bytes)
                            / static_cast<double>(metrics_before.model_size_bytes);
        rec.actual_memory_reduction = std::max(0.0, actual);
    }

    // Calculate actual RAM freed
    MemoryBytes ram_used_before = resources_before.ram_total - resources_before.ram_available;
    MemoryBytes ram_used_after  = resources_after.ram_total - resources_after.ram_available;
    double actual_ram_freed = 0.0;
    if (ram_used_before > 0) {
        actual_ram_freed = 1.0 - static_cast<double>(ram_used_after)
                               / static_cast<double>(ram_used_before);
    }

    rec.success = (rec.actual_memory_reduction > 0.0)
                || (plan.type == OptimizationType::LayerOffload)
                || (plan.type == OptimizationType::MemoryCompact);

    rec.detail = "expected_reduction=" + std::to_string(rec.expected_memory_reduction)
               + " actual_reduction=" + std::to_string(rec.actual_memory_reduction)
               + " ram_freed=" + std::to_string(actual_ram_freed)
               + " success=" + (rec.success ? "true" : "false");

    history_.push_back(rec);
    LOG_INFO("Feedback recorded: %s | %s",
             plan.type == OptimizationType::QuantizationINT8 ? "QuantINT8" :
             plan.type == OptimizationType::QuantizationFP16 ? "QuantFP16" :
             plan.type == OptimizationType::LayerOffload ? "LayerOffload" :
             plan.type == OptimizationType::PruningLite ? "Pruning" :
             plan.type == OptimizationType::MemoryCompact ? "MemCompact" : "?",
             rec.detail.c_str());
}

void DecisionEngine::setThreshold(ResourceScore threshold) {
    min_resource_score_ = threshold;
}

bool DecisionEngine::isMemoryConstrained(const ResourceSnapshot& resources) const {
    return resources.ram_usage_ratio() > kHighMemThreshold
        || (resources.vram_total > 0 && resources.vram_usage_ratio() > kHighMemThreshold);
}

bool DecisionEngine::isComputeConstrained(const ResourceSnapshot& resources) const {
    return resources.cpu_utilization > kHighComputeThreshold
        || resources.gpu_utilization > kHighComputeThreshold;
}

OptimizationType DecisionEngine::selectOptimization(
    const ResourceSnapshot& resources, const ModelMetrics& metrics)
{
    double urgency = computeUrgency(resources);

    if (urgency > 0.9) {
        if (!isRedundant(OptimizationType::QuantizationINT8, metrics.model_name))
            return OptimizationType::QuantizationINT8;
        if (!isRedundant(OptimizationType::QuantizationFP16, metrics.model_name))
            return OptimizationType::QuantizationFP16;
        return OptimizationType::PruningLite;
    } else if (urgency > 0.7) {
        if (!isRedundant(OptimizationType::QuantizationFP16, metrics.model_name))
            return OptimizationType::QuantizationFP16;
        return OptimizationType::MemoryCompact;
    }

    if (resources.gpu_utilization == 0.0f && resources.vram_total > 0
        && !isRedundant(OptimizationType::LayerOffload, metrics.model_name)) {
        return OptimizationType::LayerOffload;
    }

    return OptimizationType::MemoryCompact;
}

double DecisionEngine::computeUrgency(const ResourceSnapshot& resources) const {
    double mem_urgency = std::max(resources.ram_usage_ratio(),
        resources.vram_total > 0 ? resources.vram_usage_ratio() : 0.0);

    if (mem_urgency > kCriticalMemThreshold) return 1.0;
    if (mem_urgency > kHighMemThreshold) {
        return (mem_urgency - kHighMemThreshold) / (kCriticalMemThreshold - kHighMemThreshold);
    }

    return 0.0;
}

bool DecisionEngine::isRedundant(const OptimizationType& type,
                                  const std::string& model_name) const
{
    if (history_.empty()) return false;

    // Look at the last 3 records for this model + type
    int count = 0;
    int failures = 0;
    for (auto it = history_.rbegin(); it != history_.rend() && count < 3; ++it) {
        if (it->type == type && it->model_name == model_name) {
            count++;
            if (!it->success) failures++;
        }
    }

    // If the last 2 attempts for this type+model failed, it's redundant
    if (failures >= 2 && count >= 2) {
        LOG_DEBUG("Redundant check: %s on %s -> %d/%d failed",
                  type == OptimizationType::QuantizationINT8 ? "QuantINT8" :
                  type == OptimizationType::QuantizationFP16 ? "QuantFP16" :
                  type == OptimizationType::LayerOffload ? "LayerOffload" : "?",
                  model_name.c_str(), failures, count);
        return true;
    }

    return false;
}

double DecisionEngine::adaptiveMemoryReduction(OptimizationType type) const {
    static constexpr double defaults[] = {
        0.75, // QuantizationINT8
        0.50, // QuantizationFP16
        0.30, // PruningLite
        0.10, // MemoryCompact
        0.0,  // LayerFusion
        0.0,  // LayerOffload
        0.0   // None
    };
    int idx = static_cast<int>(type);
    double def = (idx >= 0 && idx < 7) ? defaults[idx] : 0.0;

    // Look at history for this optimization type
    double total = 0.0;
    int count = 0;
    for (const auto& rec : history_) {
        if (rec.type == type && rec.success) {
            total += rec.actual_memory_reduction;
            count++;
        }
    }

    if (count > 0) {
        double avg = total / count;
        // Blend default with historical average (weighted toward history)
        double blended = (def * 0.3) + (avg * 0.7);
        LOG_DEBUG("Adaptive %s: default=%.2f, avg_actual=%.2f (n=%d) -> %.2f",
                  type == OptimizationType::QuantizationINT8 ? "QuantINT8" :
                  type == OptimizationType::QuantizationFP16 ? "QuantFP16" : "?",
                  def, avg, count, blended);
        return blended;
    }

    return def;
}

double DecisionEngine::adaptiveAccuracyImpact(OptimizationType type) const {
    static constexpr double defaults[] = {
        0.02,  // QuantizationINT8
        0.001, // QuantizationFP16
        0.05,  // PruningLite
        0.0,   // MemoryCompact
        0.0,   // LayerFusion
        0.0,   // LayerOffload
        0.0    // None
    };
    int idx = static_cast<int>(type);
    return (idx >= 0 && idx < 7) ? defaults[idx] : 0.0;
}

} // namespace oraculo
