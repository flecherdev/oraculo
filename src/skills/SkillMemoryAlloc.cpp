#include "skills/SkillMemoryAlloc.hpp"
#include <algorithm>

namespace oraculo {

SkillMemoryAlloc::SkillMemoryAlloc() {
    AllocationBlock pool;
    pool.size = 4ULL * 1024 * 1024 * 1024; // 4 GB pool
    pool.is_free = true;
    blocks_.push_back(pool);
    total_pool_size_ = pool.size;
}

std::string SkillMemoryAlloc::name() const {
    return "MemoryAlloc";
}

SkillResult SkillMemoryAlloc::execute(const SkillContext& ctx) {
    SkillResult r;
    defragment();
    r.success = true;
    r.message = "Memory pool defragmented: "
                + std::to_string(totalFree() / (1024 * 1024)) + " MB free";
    return r;
}

MemoryBytes SkillMemoryAlloc::estimatedMemoryRequirement() const {
    return 64ULL * 1024 * 1024;
}

bool SkillMemoryAlloc::isCompatibleWith(const ResourceSnapshot& resources) const {
    return resources.ram_available >= estimatedMemoryRequirement();
}

OptimizationType SkillMemoryAlloc::optimizationType() const {
    return OptimizationType::MemoryCompact;
}

MemoryBytes SkillMemoryAlloc::allocate(MemoryBytes size) {
    size_t idx = findFreeBlock(size);
    if (idx == blocks_.size()) return 0;

    MemoryBytes offset = blocks_[idx].offset;
    MemoryBytes remaining = blocks_[idx].size - size;

    if (remaining > 0) {
        AllocationBlock remainder;
        remainder.offset = offset + size;
        remainder.size = remaining;
        remainder.is_free = true;
        blocks_.insert(blocks_.begin() + idx + 1, remainder);
    }

    blocks_[idx].size = size;
    blocks_[idx].is_free = false;
    return offset;
}

void SkillMemoryAlloc::deallocate(MemoryBytes handle) {
    for (auto& block : blocks_) {
        if (block.offset == handle && !block.is_free) {
            block.is_free = true;
            coalesce();
            return;
        }
    }
}

void SkillMemoryAlloc::defragment() {
    coalesce();
    std::sort(blocks_.begin(), blocks_.end(),
        [](const AllocationBlock& a, const AllocationBlock& b) {
            return a.offset < b.offset;
        });
}

MemoryBytes SkillMemoryAlloc::totalFree() const {
    MemoryBytes free = 0;
    for (const auto& block : blocks_) {
        if (block.is_free) free += block.size;
    }
    return free;
}

MemoryBytes SkillMemoryAlloc::largestFreeBlock() const {
    MemoryBytes largest = 0;
    for (const auto& block : blocks_) {
        if (block.is_free && block.size > largest)
            largest = block.size;
    }
    return largest;
}

void SkillMemoryAlloc::coalesce() {
    if (blocks_.empty()) return;

    std::sort(blocks_.begin(), blocks_.end(),
        [](const AllocationBlock& a, const AllocationBlock& b) {
            return a.offset < b.offset;
        });

    std::vector<AllocationBlock> merged;
    for (const auto& block : blocks_) {
        if (!merged.empty() && merged.back().is_free && block.is_free
            && merged.back().offset + merged.back().size == block.offset) {
            merged.back().size += block.size;
        } else {
            merged.push_back(block);
        }
    }

    blocks_ = std::move(merged);
}

size_t SkillMemoryAlloc::findFreeBlock(MemoryBytes size) {
    for (size_t i = 0; i < blocks_.size(); ++i) {
        if (blocks_[i].is_free && blocks_[i].size >= size)
            return i;
    }
    return blocks_.size();
}

} // namespace oraculo
