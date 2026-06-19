#include "memory/MemoryManager.hpp"
#include <algorithm>

namespace oraculo {

MemoryManager::MemoryManager()
    : hw_monitor_(std::make_unique<HardwareMonitor>())
    , limits_(ResourceLimits::detect())
    , last_poll_(std::chrono::steady_clock::now())
{
    refresh();
}

MemoryManager::MemoryManager(ResourceLimits limits)
    : hw_monitor_(std::make_unique<HardwareMonitor>())
    , limits_(limits)
    , last_poll_(std::chrono::steady_clock::now())
{
    refresh();
}

ResourceSnapshot MemoryManager::pollResources() {
    refresh();
    return last_snapshot_;
}

void MemoryManager::setHardwareLimits(const ResourceLimits& limits) {
    limits_ = limits;
}

MemoryBytes MemoryManager::getAvailableRAM() const {
    return last_snapshot_.ram_available;
}

MemoryBytes MemoryManager::getAvailableVRAM() const {
    return last_snapshot_.vram_available;
}

bool MemoryManager::hasDevice(DeviceType device) const {
    auto devices = hw_monitor_->enumerateDevices();
    for (const auto& d : devices) {
        if (d.type == device && d.available) return true;
    }
    return false;
}

bool MemoryManager::canFitModel(const ModelMetrics& metrics) const {
    MemoryBytes effective_ram = limits_.effectiveMaxRAM();
    MemoryBytes effective_vram = limits_.effectiveMaxVRAM();

    if (effective_vram > 0) {
        return metrics.model_size_bytes <= effective_vram
            || metrics.model_size_bytes <= effective_ram;
    }
    return metrics.model_size_bytes <= effective_ram;
}

ResourceScore MemoryManager::computeResourceScore(const ModelMetrics& metrics) const {
    if (!canFitModel(metrics)) return 0.0;

    double ram_score = last_snapshot_.ram_total > 0
        ? static_cast<double>(last_snapshot_.ram_available) / static_cast<double>(last_snapshot_.ram_total)
        : 0.0;

    double vram_score = 1.0;
    if (last_snapshot_.vram_total > 0) {
        vram_score = static_cast<double>(last_snapshot_.vram_available)
                   / static_cast<double>(last_snapshot_.vram_total);
    }

    return std::min(ram_score, vram_score);
}

MemoryBytes MemoryManager::allocate(MemoryBytes size, DeviceType device, const std::string& tag) {
    refresh();
    MemoryBytes safe_size = computeSafeAllocation(size, device);
    if (safe_size == 0) return 0;

    AllocationRecord rec;
    rec.handle = next_handle_++;
    rec.size = safe_size;
    rec.device = device;
    rec.tag = tag;
    rec.allocated_at = std::chrono::steady_clock::now();
    allocations_[rec.handle] = rec;

    return rec.handle;
}

void MemoryManager::deallocate(MemoryBytes handle) {
    allocations_.erase(handle);
}

MemoryBytes MemoryManager::totalAllocated() const {
    MemoryBytes total = 0;
    for (const auto& [_, rec] : allocations_) {
        total += rec.size;
    }
    return total;
}

OptimizationPlan MemoryManager::suggestMemoryOptimization(const ModelMetrics& metrics) const {
    OptimizationPlan plan;
    double usage = last_snapshot_.ram_usage_ratio();

    if (usage > 0.9) {
        plan.type = OptimizationType::QuantizationINT8;
        plan.expected_memory_reduction_ratio = 0.75;
        plan.freed_bytes = metrics.model_size_bytes * 3 / 4;
        plan.requires_model_reload = true;
    } else if (usage > 0.75) {
        plan.type = OptimizationType::MemoryCompact;
        plan.expected_memory_reduction_ratio = 0.1;
        plan.freed_bytes = metrics.model_size_bytes / 10;
        plan.requires_model_reload = false;
    }

    return plan;
}

void MemoryManager::refresh() {
    last_snapshot_ = hw_monitor_->sample();
    last_poll_ = std::chrono::steady_clock::now();
}

MemoryBytes MemoryManager::computeSafeAllocation(MemoryBytes requested, DeviceType device) const {
    MemoryBytes available = (device == DeviceType::CUDA || device == DeviceType::Metal)
        ? last_snapshot_.vram_available
        : last_snapshot_.ram_available;

    MemoryBytes limit = (device == DeviceType::CUDA || device == DeviceType::Metal)
        ? limits_.effectiveMaxVRAM()
        : limits_.effectiveMaxRAM();

    // limit already includes safety margin, so just check against available
    if (requested > available || requested > limit) return 0;
    return requested;
}

} // namespace oraculo
