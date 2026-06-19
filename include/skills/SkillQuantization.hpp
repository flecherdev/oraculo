#pragma once

#include "ISkill.hpp"

namespace oraculo {

class SkillQuantization : public ISkill {
public:
    explicit SkillQuantization(OptimizationType type = OptimizationType::QuantizationINT8);

    std::string name() const override;
    SkillResult execute(const SkillContext& ctx) override;
    MemoryBytes estimatedMemoryRequirement() const override;
    bool isCompatibleWith(const ResourceSnapshot& resources) const override;
    OptimizationType optimizationType() const override;

    void setTargetBits(int bits);
    int targetBits() const;

private:
    OptimizationType type_;
    int target_bits_{8};
    bool supports_fp16_{false};

    SkillResult quantize_int8(const SkillContext& ctx);
    SkillResult quantize_fp16(const SkillContext& ctx);
};

} // namespace oraculo
