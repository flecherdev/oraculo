#pragma once

#include <memory>
#include <unordered_map>
#include <chrono>
#include "core/Types.hpp"
#include "HardwareMonitor.hpp"
#include "ModelSpecs.hpp"
#include "ResourceLimits.hpp"

namespace oraculo {

struct AllocationRecord {
    MemoryBytes handle{0};
    MemoryBytes size{0};
    DeviceType device{DeviceType::CPU};
    std::string tag;
    std::chrono::steady_clock::time_point allocated_at;
};

class MemoryManager {
public:
    MemoryManager();
    explicit MemoryManager(ResourceLimits limits);

    ResourceSnapshot pollResources();
    void setHardwareLimits(const ResourceLimits& limits);
    const ResourceLimits& limits() const { return limits_; }

    MemoryBytes getAvailableRAM() const;
    MemoryBytes getAvailableVRAM() const;
    bool hasDevice(DeviceType device) const;
    bool canFitModel(const ModelMetrics& metrics) const;
    ResourceScore computeResourceScore(const ModelMetrics& metrics) const;

    MemoryBytes allocate(MemoryBytes size, DeviceType device, const std::string& tag = "");
    void deallocate(MemoryBytes handle);
    MemoryBytes totalAllocated() const;
    size_t allocationCount() const { return allocations_.size(); }

    OptimizationPlan suggestMemoryOptimization(const ModelMetrics& metrics) const;

private:
    MemoryBytes next_handle_{1};
    std::unique_ptr<HardwareMonitor> hw_monitor_;
    ResourceLimits limits_;
    ResourceSnapshot last_snapshot_;
    std::unordered_map<MemoryBytes, AllocationRecord> allocations_;
    std::chrono::steady_clock::time_point last_poll_;

    void refresh();
    MemoryBytes computeSafeAllocation(MemoryBytes requested, DeviceType device) const;
};

} // namespace oraculo
