#pragma once

#include <vector>
#include <cstdint>
#include <chrono>
#include "core/Types.hpp"

namespace oraculo {

struct DeviceInfo {
    DeviceType type{DeviceType::CPU};
    std::string name;
    MemoryBytes total_memory{0};
    MemoryBytes available_memory{0};
    ComputeUnits compute_capacity{0.0f};
    uint32_t compute_units{0};
    bool available{false};
};

class HardwareMonitor {
public:
    HardwareMonitor();
    ~HardwareMonitor();

    ResourceSnapshot sample();
    std::vector<DeviceInfo> enumerateDevices() const;
    DeviceInfo queryDevice(DeviceType type) const;

    void setPollingIntervalMs(uint32_t ms);
    uint32_t pollingIntervalMs() const { return polling_interval_ms_; }

private:
    uint32_t polling_interval_ms_{500};

    struct CpuLoadDelta {
        uint64_t user{0}, nice{0}, system{0}, idle{0};
        bool valid{false};
    };
    CpuLoadDelta prev_cpu_load_;

    ResourceSnapshot sampleCPU();
    ResourceSnapshot sampleCUDA();
    ResourceSnapshot sampleMetal();
    ResourceSnapshot sampleLinux();

    MemoryBytes readTotalRAM() const;
    MemoryBytes readAvailRAM() const;
    uint32_t readCPUCount() const;
    double readCPUUtilization(CpuLoadDelta& delta);
    double readGPUUtilization() const;
    DeviceInfo probeIntegratedGPU() const;
    DeviceInfo probeDiscreteGPU() const;
};

} // namespace oraculo
