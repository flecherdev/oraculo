#pragma once

#include <string>
#include <memory>
#include "core/Types.hpp"

namespace oraculo {

class ISkill {
public:
    virtual ~ISkill() = default;

    virtual std::string name() const = 0;
    virtual SkillResult execute(const SkillContext& ctx) = 0;
    virtual MemoryBytes estimatedMemoryRequirement() const = 0;
    virtual bool isCompatibleWith(const ResourceSnapshot& resources) const = 0;
    virtual OptimizationType optimizationType() const = 0;
};

using SkillPtr = std::unique_ptr<ISkill>;

} // namespace oraculo
