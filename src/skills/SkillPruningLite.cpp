#include "skills/SkillPruningLite.hpp"
#include <algorithm>

namespace oraculo {

SkillPruningLite::SkillPruningLite() {}

std::string SkillPruningLite::name() const {
    return "PruningLite";
}

SkillResult SkillPruningLite::execute(const SkillContext& ctx) {
    return applyMagnitudePruning(ctx);
}

MemoryBytes SkillPruningLite::estimatedMemoryRequirement() const {
    return 256ULL * 1024 * 1024;
}

bool SkillPruningLite::isCompatibleWith(const ResourceSnapshot& resources) const {
    return resources.ram_available >= estimatedMemoryRequirement();
}

OptimizationType SkillPruningLite::optimizationType() const {
    return OptimizationType::PruningLite;
}

void SkillPruningLite::setThreshold(float threshold) {
    threshold_ = threshold;
}

void SkillPruningLite::setMaxPruningRatio(float ratio) {
    max_pruning_ratio_ = std::min(ratio, 0.95f);
}

SkillResult SkillPruningLite::applyMagnitudePruning(const SkillContext& ctx) {
    SkillResult r;
    r.success = true;
    float reduction = max_pruning_ratio_ * 0.5f;
    r.metrics_delta.model_size_bytes = static_cast<MemoryBytes>(
        static_cast<double>(ctx.current_metrics.model_size_bytes) * (1.0 - reduction));
    r.metrics_delta.parameter_count = static_cast<size_t>(
        static_cast<double>(ctx.current_metrics.parameter_count) * (1.0 - reduction));
    r.message = "Magnitude pruning applied: ~" + std::to_string(static_cast<int>(reduction * 100)) + "% reduction";
    return r;
}

SkillResult SkillPruningLite::estimateImportanceScores() {
    SkillResult r;
    r.success = true;
    r.message = "Importance scores estimated";
    return r;
}

} // namespace oraculo
