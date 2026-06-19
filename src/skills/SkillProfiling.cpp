#include "skills/SkillProfiling.hpp"
#include <numeric>

namespace oraculo {

SkillProfiling::SkillProfiling()
    : profile_start_(std::chrono::steady_clock::now()) {}

std::string SkillProfiling::name() const {
    return "Profiling";
}

SkillResult SkillProfiling::execute(const SkillContext& ctx) {
    SkillResult r;
    r.success = true;

    ProfileSample sample;
    sample.layer_name = "full_model";
    sample.inference_ms = ctx.current_metrics.inference_latency_ms;
    sample.memory_used = ctx.current_metrics.inference_memory_peak;
    sample.flops = ctx.current_metrics.inference_flops;
    samples_.push_back(sample);

    r.metrics_delta = ctx.current_metrics;
    r.message = "Profile sample collected: " + std::to_string(samples_.size()) + " total";
    return r;
}

MemoryBytes SkillProfiling::estimatedMemoryRequirement() const {
    return 32ULL * 1024 * 1024;
}

bool SkillProfiling::isCompatibleWith(const ResourceSnapshot& resources) const {
    return true;
}

OptimizationType SkillProfiling::optimizationType() const {
    return OptimizationType::None;
}

void SkillProfiling::reset() {
    samples_.clear();
    profile_start_ = std::chrono::steady_clock::now();
}

const std::vector<ProfileSample>& SkillProfiling::samples() const {
    return samples_;
}

ProfileSample SkillProfiling::aggregate() const {
    if (samples_.empty()) return {};

    ProfileSample agg;
    agg.layer_name = "aggregate";
    double total_ms = 0.0;
    MemoryBytes total_mem = 0;

    for (const auto& s : samples_) {
        total_ms += s.inference_ms;
        total_mem += s.memory_used;
        agg.flops += s.flops;
    }

    agg.inference_ms = total_ms / samples_.size();
    agg.memory_used = total_mem / samples_.size();
    return agg;
}

} // namespace oraculo
