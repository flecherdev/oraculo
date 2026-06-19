#pragma once

#include "ISkill.hpp"
#include <vector>

namespace oraculo {

struct AllocationBlock {
    MemoryBytes offset{0};
    MemoryBytes size{0};
    bool is_free{true};
};

class SkillMemoryAlloc : public ISkill {
public:
    SkillMemoryAlloc();

    std::string name() const override;
    SkillResult execute(const SkillContext& ctx) override;
    MemoryBytes estimatedMemoryRequirement() const override;
    bool isCompatibleWith(const ResourceSnapshot& resources) const override;
    OptimizationType optimizationType() const override;

    MemoryBytes allocate(MemoryBytes size);
    void deallocate(MemoryBytes handle);
    void defragment();
    MemoryBytes totalFree() const;
    MemoryBytes largestFreeBlock() const;

private:
    std::vector<AllocationBlock> blocks_;
    MemoryBytes total_pool_size_{0};

    void coalesce();
    size_t findFreeBlock(MemoryBytes size);
};

} // namespace oraculo
