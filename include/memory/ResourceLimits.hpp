#pragma once

#include "core/Types.hpp"

namespace oraculo {

struct ResourceLimits {
    MemoryBytes max_ram_usage{0};
    MemoryBytes max_vram_usage{0};
    MemoryBytes safety_margin{256ULL * 1024 * 1024};
    double max_cpu_utilization{0.9};
    double max_gpu_utilization{0.95};
    uint32_t min_cpu_cores{1};
    bool allow_swap{false};
    double vram_reserve_ratio{0.1};

    MemoryBytes effectiveMaxRAM() const {
        return max_ram_usage > safety_margin
            ? max_ram_usage - safety_margin
            : 0;
    }

    MemoryBytes effectiveMaxVRAM() const {
        uint64_t reserve = static_cast<uint64_t>(
            static_cast<double>(max_vram_usage) * vram_reserve_ratio);
        return max_vram_usage > reserve + safety_margin
            ? max_vram_usage - reserve - safety_margin
            : 0;
    }

    static ResourceLimits detect();
};

} // namespace oraculo
