#include "memory/ResourceLimits.hpp"
#include "memory/HardwareMonitor.hpp"
#include <thread>

namespace oraculo {

ResourceLimits ResourceLimits::detect() {
    HardwareMonitor monitor;
    auto snap = monitor.sample();

    ResourceLimits limits;
    limits.max_ram_usage = snap.ram_total;
    limits.max_vram_usage = snap.vram_total;
    // safety margin = 5% of total RAM, min 64MB, max 512MB
    limits.safety_margin = std::max(64ULL * 1024 * 1024,
        std::min(512ULL * 1024 * 1024,
                 snap.ram_total / 20));
    limits.max_cpu_utilization = 0.9;
    limits.max_gpu_utilization = 0.95;
    limits.min_cpu_cores = snap.cpu_cores_available;
    limits.allow_swap = false;
    limits.vram_reserve_ratio = 0.1;
    return limits;
}

} // namespace oraculo
