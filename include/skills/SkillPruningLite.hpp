#pragma once

#include "ISkill.hpp"

namespace oraculo {

class SkillPruningLite : public ISkill {
public:
    SkillPruningLite();

    std::string name() const override;
    SkillResult execute(const SkillContext& ctx) override;
    MemoryBytes estimatedMemoryRequirement() const override;
    bool isCompatibleWith(const ResourceSnapshot& resources) const override;
    OptimizationType optimizationType() const override;

    void setThreshold(float threshold);
    void setMaxPruningRatio(float ratio);

private:
    float threshold_{0.01f};
    float max_pruning_ratio_{0.3f};

    SkillResult applyMagnitudePruning(const SkillContext& ctx);
    SkillResult estimateImportanceScores();
};

} // namespace oraculo
