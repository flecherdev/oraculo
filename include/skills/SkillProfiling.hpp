#pragma once

#include "ISkill.hpp"
#include <vector>
#include <chrono>

namespace oraculo {

struct ProfileSample {
    std::string layer_name;
    double inference_ms{0.0};
    MemoryBytes memory_used{0};
    ComputeUnits flops{0.0f};
};

class SkillProfiling : public ISkill {
public:
    SkillProfiling();

    std::string name() const override;
    SkillResult execute(const SkillContext& ctx) override;
    MemoryBytes estimatedMemoryRequirement() const override;
    bool isCompatibleWith(const ResourceSnapshot& resources) const override;
    OptimizationType optimizationType() const override;

    void reset();
    const std::vector<ProfileSample>& samples() const;
    ProfileSample aggregate() const;

private:
    std::vector<ProfileSample> samples_;
    std::chrono::steady_clock::time_point profile_start_;
};

} // namespace oraculo
