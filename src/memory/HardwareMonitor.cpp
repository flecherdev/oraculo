#include "memory/HardwareMonitor.hpp"

#include <thread>
#include <chrono>
#include <fstream>
#include <string>
#include <cstring>
#include <algorithm>

// --- macOS / Mach ---
#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/host_info.h>
#include <mach/mach_host.h>
#include <mach/vm_statistics.h>
#include <sys/sysctl.h>
#include <sys/types.h>
#include <sys/param.h>
#endif

// --- IOKit (macOS GPU) ---
#if defined(__APPLE__)
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <IOKit/graphics/IOGraphicsLib.h>
#endif

// --- Linux ---
#if defined(__linux__)
#include <unistd.h>
#endif

namespace oraculo {

HardwareMonitor::HardwareMonitor() {
    // Seed CPU load with first sample so delta is meaningful from sample #2
    sampleCPU();
}

HardwareMonitor::~HardwareMonitor() {}

// ─── public sample() ────────────────────────────────────────────────────────

ResourceSnapshot HardwareMonitor::sample() {
#if defined(__APPLE__)
    return sampleCPU();
#elif defined(__linux__)
    return sampleLinux();
#else
    return sampleCPU();
#endif
}

// ─── device enumeration ─────────────────────────────────────────────────────

std::vector<DeviceInfo> HardwareMonitor::enumerateDevices() const {
    std::vector<DeviceInfo> devices;

    DeviceInfo cpu;
    cpu.type = DeviceType::CPU;
    cpu.name = "CPU";
    cpu.total_memory = const_cast<HardwareMonitor*>(this)->readTotalRAM();
    cpu.available_memory = const_cast<HardwareMonitor*>(this)->readAvailRAM();
    cpu.compute_units = const_cast<HardwareMonitor*>(this)->readCPUCount();
    cpu.available = true;
    devices.push_back(cpu);

    auto igpu = probeIntegratedGPU();
    if (igpu.available) devices.push_back(igpu);

    auto dgpu = probeDiscreteGPU();
    if (dgpu.available) devices.push_back(dgpu);

    return devices;
}

DeviceInfo HardwareMonitor::queryDevice(DeviceType type) const {
    switch (type) {
        case DeviceType::CPU: {
            DeviceInfo info;
            info.type = DeviceType::CPU;
            info.name = "CPU";
            info.total_memory = const_cast<HardwareMonitor*>(this)->readTotalRAM();
            info.available_memory = const_cast<HardwareMonitor*>(this)->readAvailRAM();
            info.compute_units = const_cast<HardwareMonitor*>(this)->readCPUCount();
            info.available = true;
            return info;
        }
        case DeviceType::Metal:
            return const_cast<HardwareMonitor*>(this)->probeIntegratedGPU();
        case DeviceType::CUDA:
        case DeviceType::OpenCL:
        default:
            return {};
    }
}

void HardwareMonitor::setPollingIntervalMs(uint32_t ms) {
    polling_interval_ms_ = ms;
}

// ─── macOS CPU + RAM ────────────────────────────────────────────────────────

#if defined(__APPLE__)

MemoryBytes HardwareMonitor::readTotalRAM() const {
    uint64_t mem = 0;
    size_t len = sizeof(mem);
    sysctlbyname("hw.memsize", &mem, &len, nullptr, 0);
    return mem;
}

MemoryBytes HardwareMonitor::readAvailRAM() const {
    vm_statistics64_data_t vm_stats;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                          (host_info64_t)&vm_stats, &count) != KERN_SUCCESS) {
        return 0;
    }

    uint64_t page_size;
    vm_size_t ps = 0;
    host_page_size(mach_host_self(), &ps);
    page_size = ps;

    uint64_t free_pages   = vm_stats.free_count;
    uint64_t purgable     = vm_stats.purgeable_count;
    uint64_t compressed   = vm_stats.compressor_page_count;

    // available ≈ free + purgable (the OS can reclaim these)
    return (free_pages + purgable) * page_size;
}

uint32_t HardwareMonitor::readCPUCount() const {
    int count = 0;
    size_t len = sizeof(count);
    sysctlbyname("hw.logicalcpu", &count, &len, nullptr, 0);
    return static_cast<uint32_t>(count);
}

double HardwareMonitor::readCPUUtilization(CpuLoadDelta& delta) {
    host_cpu_load_info_data_t load;
    mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
    if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO,
                        (host_info_t)&load, &count) != KERN_SUCCESS) {
        return 0.0;
    }

    uint64_t user   = load.cpu_ticks[CPU_STATE_USER];
    uint64_t nice   = load.cpu_ticks[CPU_STATE_NICE];
    uint64_t system = load.cpu_ticks[CPU_STATE_SYSTEM];
    uint64_t idle   = load.cpu_ticks[CPU_STATE_IDLE];

    if (!delta.valid) {
        delta = {user, nice, system, idle, true};
        return 0.0; // first sample, no delta yet
    }

    uint64_t d_user   = user   - delta.user;
    uint64_t d_nice   = nice   - delta.nice;
    uint64_t d_system = system - delta.system;
    uint64_t d_idle   = idle   - delta.idle;
    uint64_t d_total  = d_user + d_nice + d_system + d_idle;

    delta = {user, nice, system, idle, true};

    if (d_total == 0) return 0.0;
    return 1.0 - static_cast<double>(d_idle) / static_cast<double>(d_total);
}

double HardwareMonitor::readGPUUtilization() const {
#if defined(__APPLE__)
    io_iterator_t iter = 0;
    IOServiceGetMatchingServices(kIOMainPortDefault,
        IOServiceMatching("AGXAccelerator"), &iter);

    io_service_t service;
    double utilization = 0.0;
    if ((service = IOIteratorNext(iter)) != 0) {
        CFTypeRef stats = IORegistryEntryCreateCFProperty(service,
            CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (stats) {
            if (CFDictionaryGetTypeID() == CFGetTypeID(stats)) {
                CFDictionaryRef dict = (CFDictionaryRef)stats;
                CFNumberRef busy = (CFNumberRef)CFDictionaryGetValue(dict,
                    CFSTR("GPU Core Utilization"));
                if (busy && CFNumberGetTypeID() == CFGetTypeID(busy)) {
                    float val = 0.0f;
                    CFNumberGetValue(busy, kCFNumberFloatType, &val);
                    utilization = static_cast<double>(val);
                }
            }
            CFRelease(stats);
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(iter);
    return utilization;
#else
    return 0.0;
#endif
}

DeviceInfo HardwareMonitor::probeIntegratedGPU() const {
    DeviceInfo info;
    info.type = DeviceType::Metal;

#if defined(__APPLE__)
    // Apple Silicon → unified GPU via IOKit "AGXAccelerator"
    io_iterator_t iter = 0;
    IOServiceGetMatchingServices(kIOMainPortDefault,
        IOServiceMatching("AGXAccelerator"), &iter);

    io_service_t service;
    if ((service = IOIteratorNext(iter)) != 0) {
        info.available = true;
        info.name = "Apple GPU";

        uint32_t core_count = 0;
        CFTypeRef cores = IORegistryEntryCreateCFProperty(service,
            CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (cores) {
            CFNumberGetValue((CFNumberRef)cores, kCFNumberSInt32Type, &core_count);
            CFRelease(cores);
        }
        info.compute_units = core_count;

        // On Apple Silicon, VRAM = system RAM (unified)
        info.total_memory = const_cast<HardwareMonitor*>(this)->readTotalRAM();
        info.available_memory = const_cast<HardwareMonitor*>(this)->readAvailRAM();

        IOObjectRelease(service);
    }
    IOObjectRelease(iter);
#endif

    return info;
}

DeviceInfo HardwareMonitor::probeDiscreteGPU() const {
    DeviceInfo info;
    info.type = DeviceType::CUDA;

#if defined(__APPLE__)
    // Look for AMD/Intel discrete GPUs via IOKit
    io_iterator_t iter = 0;
    IOServiceGetMatchingServices(kIOMainPortDefault,
        IOServiceMatching("IOPCIDevice"), &iter);

    io_service_t service;
    while ((service = IOIteratorNext(iter)) != 0) {
        CFTypeRef name = IORegistryEntryCreateCFProperty(service,
            CFSTR("IOName"), kCFAllocatorDefault, 0);
        if (name) {
            char buf[128] = {};
            CFStringGetCString((CFStringRef)name, buf, sizeof(buf),
                               kCFStringEncodingUTF8);
            CFRelease(name);

            std::string n(buf);
            // NVIDIA or AMD GPU PCI device
            if (n.find("display") != std::string::npos ||
                n.find("gpu") != std::string::npos ||
                n.find("nv") != std::string::npos) {

                CFTypeRef model = IORegistryEntryCreateCFProperty(service,
                    CFSTR("model"), kCFAllocatorDefault, 0);
                if (model) {
                    char mbuf[256] = {};
                    CFStringGetCString((CFStringRef)model, mbuf, sizeof(mbuf),
                                       kCFStringEncodingUTF8);
                    CFRelease(model);
                    info.name = mbuf;
                }

                // VRAM
                CFTypeRef vram = IORegistryEntryCreateCFProperty(service,
                    CFSTR("VRAM,totalMB"), kCFAllocatorDefault, 0);
                if (!vram) {
                    vram = IORegistryEntryCreateCFProperty(service,
                        CFSTR("video-ram"), kCFAllocatorDefault, 0);
                }
                if (vram) {
                    uint64_t vram_mb = 0;
                    CFNumberGetValue((CFNumberRef)vram,
                        kCFNumberSInt64Type, &vram_mb);
                    info.total_memory = vram_mb * 1024ULL * 1024ULL;
                    info.available_memory = info.total_memory;
                    CFRelease(vram);
                }

                info.available = true;
                info.compute_units = 1;
                IOObjectRelease(service);
                break;
            }
        }
        IOObjectRelease(service);
    }
    IOObjectRelease(iter);
#endif

    return info;
}

ResourceSnapshot HardwareMonitor::sampleCPU() {
    ResourceSnapshot snap;
    snap.primary_device = DeviceType::CPU;
    snap.ram_total = readTotalRAM();
    snap.ram_available = readAvailRAM();
    snap.cpu_cores_available = readCPUCount();
    snap.cpu_utilization = static_cast<float>(readCPUUtilization(prev_cpu_load_));
    snap.timestamp_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();

    snap.gpu_utilization = static_cast<float>(readGPUUtilization());

    // also probe GPU
    auto igpu = probeIntegratedGPU();
    if (igpu.available) {
        snap.primary_device = DeviceType::Metal;
        snap.vram_total = igpu.total_memory;
        snap.vram_available = igpu.available_memory;
    } else {
        auto dgpu = probeDiscreteGPU();
        if (dgpu.available) {
            snap.vram_total = dgpu.total_memory;
            snap.vram_available = dgpu.available_memory;
        }
    }

    return snap;
}

#endif // __APPLE__

// ─── CUDA / NVML ───────────────────────────────────────────────────────────

#ifdef ORACULO_CUDA
#include <nvml.h>
#endif

ResourceSnapshot HardwareMonitor::sampleCUDA() {
    ResourceSnapshot snap;
    snap.primary_device = DeviceType::CUDA;
    snap.ram_total = readTotalRAM();
    snap.ram_available = readAvailRAM();
    snap.cpu_cores_available = readCPUCount();
    snap.cpu_utilization = static_cast<float>(readCPUUtilization(prev_cpu_load_));

#ifdef ORACULO_CUDA
    nvmlReturn_t ret;
    ret = nvmlInit();
    if (ret == NVML_SUCCESS) {
        nvmlDevice_t device;
        ret = nvmlDeviceGetHandleByIndex(0, &device);
        if (ret == NVML_SUCCESS) {
            nvmlMemory_t mem;
            if (nvmlDeviceGetMemoryInfo(device, &mem) == NVML_SUCCESS) {
                snap.vram_total = mem.total;
                snap.vram_available = mem.free;
            }
            nvmlUtilization_t util;
            if (nvmlDeviceGetUtilizationRates(device, &util) == NVML_SUCCESS) {
                snap.gpu_utilization = util.gpu / 100.0f;
            }
        }
        nvmlShutdown();
    }
#else
    snap.gpu_utilization = static_cast<float>(readGPUUtilization());
    auto dgpu = probeDiscreteGPU();
    if (dgpu.available) {
        snap.vram_total = dgpu.total_memory;
        snap.vram_available = dgpu.available_memory;
    }
#endif

    snap.timestamp_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return snap;
}

// ─── Metal ──────────────────────────────────────────────────────────────────

ResourceSnapshot HardwareMonitor::sampleMetal() {
    ResourceSnapshot snap;
    snap.primary_device = DeviceType::Metal;
    snap.ram_total = readTotalRAM();
    snap.ram_available = readAvailRAM();
    snap.cpu_cores_available = readCPUCount();
    snap.cpu_utilization = static_cast<float>(readCPUUtilization(prev_cpu_load_));
    snap.gpu_utilization = static_cast<float>(readGPUUtilization());

    auto igpu = probeIntegratedGPU();
    if (igpu.available) {
        snap.vram_total = igpu.total_memory;
        snap.vram_available = igpu.available_memory;
    }

    snap.timestamp_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return snap;
}

// ─── Linux ──────────────────────────────────────────────────────────────────

#if defined(__linux__)

MemoryBytes HardwareMonitor::readTotalRAM() const {
    uint64_t total = 0;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemTotal:", 0) == 0) {
            sscanf(line.c_str(), "MemTotal: %lu kB", &total);
            return total * 1024;
        }
    }
    return 16ULL * 1024 * 1024 * 1024; // fallback
}

MemoryBytes HardwareMonitor::readAvailRAM() const {
    uint64_t avail = 0;
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    while (std::getline(meminfo, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
            sscanf(line.c_str(), "MemAvailable: %lu kB", &avail);
            return avail * 1024;
        }
    }
    return readTotalRAM() / 2; // fallback
}

uint32_t HardwareMonitor::readCPUCount() const {
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<uint32_t>(n) : 1;
}

double HardwareMonitor::readCPUUtilization(CpuLoadDelta& delta) {
    std::ifstream stat("/proc/stat");
    std::string line;
    if (!std::getline(stat, line)) return 0.0;

    uint64_t user, nice, system, idle, iowait, irq, softirq, steal;
    sscanf(line.c_str(), "cpu  %lu %lu %lu %lu %lu %lu %lu %lu",
           &user, &nice, &system, &idle,
           &iowait, &irq, &softirq, &steal);

    if (!delta.valid) {
        delta = {user, nice, system + iowait + irq + softirq + steal,
                 idle, true};
        return 0.0;
    }

    uint64_t d_user   = user   - delta.user;
    uint64_t d_nice   = nice   - delta.nice;
    uint64_t d_system = (system + iowait + irq + softirq + steal) - delta.system;
    uint64_t d_idle   = idle   - delta.idle;
    uint64_t d_total  = d_user + d_nice + d_system + d_idle;

    delta = {user, nice, system + iowait + irq + softirq + steal,
             idle, true};

    if (d_total == 0) return 0.0;
    return 1.0 - static_cast<double>(d_idle) / static_cast<double>(d_total);
}

double HardwareMonitor::readGPUUtilization() const {
#ifdef ORACULO_CUDA
    nvmlReturn_t ret = nvmlInit();
    if (ret == NVML_SUCCESS) {
        nvmlDevice_t device;
        if (nvmlDeviceGetHandleByIndex(0, &device) == NVML_SUCCESS) {
            nvmlUtilization_t util;
            if (nvmlDeviceGetUtilizationRates(device, &util) == NVML_SUCCESS) {
                nvmlShutdown();
                return util.gpu / 100.0;
            }
        }
        nvmlShutdown();
    }
#endif
    return 0.0;
}

DeviceInfo HardwareMonitor::probeIntegratedGPU() const {
    return {}; // TODO: DRI / lspci
}

DeviceInfo HardwareMonitor::probeDiscreteGPU() const {
#ifdef ORACULO_CUDA
    DeviceInfo info;
    info.type = DeviceType::CUDA;
    nvmlReturn_t ret = nvmlInit();
    if (ret == NVML_SUCCESS) {
        nvmlDevice_t device;
        unsigned int count = 0;
        nvmlDeviceGetCount(&count);
        if (count > 0 && nvmlDeviceGetHandleByIndex(0, &device) == NVML_SUCCESS) {
            char name[256] = {};
            nvmlDeviceGetName(device, name, sizeof(name));
            info.name = name;
            info.available = true;
            info.compute_units = 1;
            nvmlMemory_t mem;
            if (nvmlDeviceGetMemoryInfo(device, &mem) == NVML_SUCCESS) {
                info.total_memory = mem.total;
                info.available_memory = mem.free;
            }
        }
        nvmlShutdown();
    }
    return info;
#else
    return {}; // NVML not compiled in
#endif
}

ResourceSnapshot HardwareMonitor::sampleLinux() {
    ResourceSnapshot snap;
    snap.primary_device = DeviceType::CPU;
    snap.ram_total = readTotalRAM();
    snap.ram_available = readAvailRAM();
    snap.cpu_cores_available = readCPUCount();
    snap.cpu_utilization = static_cast<float>(readCPUUtilization(prev_cpu_load_));

#ifdef ORACULO_CUDA
    snap.gpu_utilization = static_cast<float>(readGPUUtilization());
    auto dgpu = probeDiscreteGPU();
    if (dgpu.available) {
        snap.vram_total = dgpu.total_memory;
        snap.vram_available = dgpu.available_memory;
        // Try to get real utilization
        nvmlReturn_t ret = nvmlInit();
        if (ret == NVML_SUCCESS) {
            nvmlDevice_t device;
            if (nvmlDeviceGetHandleByIndex(0, &device) == NVML_SUCCESS) {
                nvmlUtilization_t util;
                if (nvmlDeviceGetUtilizationRates(device, &util) == NVML_SUCCESS) {
                    snap.gpu_utilization = util.gpu / 100.0f;
                }
            }
            nvmlShutdown();
        }
    }
#endif

    snap.timestamp_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return snap;
}

#endif // __linux__

// ─── fallback (non-macOS, non-Linux) ────────────────────────────────────────

#if !defined(__APPLE__) && !defined(__linux__)

MemoryBytes HardwareMonitor::readTotalRAM() const {
    return 16ULL * 1024 * 1024 * 1024;
}

MemoryBytes HardwareMonitor::readAvailRAM() const {
    return 8ULL * 1024 * 1024 * 1024;
}

uint32_t HardwareMonitor::readCPUCount() const {
    return std::thread::hardware_concurrency();
}

double HardwareMonitor::readCPUUtilization(CpuLoadDelta& delta) {
    if (!delta.valid) { delta.valid = true; return 0.0; }
    return 0.3;
}

DeviceInfo HardwareMonitor::probeIntegratedGPU() const { return {}; }
DeviceInfo HardwareMonitor::probeDiscreteGPU() const { return {}; }

ResourceSnapshot HardwareMonitor::sampleCPU() {
    ResourceSnapshot snap;
    snap.primary_device = DeviceType::CPU;
    snap.ram_total = readTotalRAM();
    snap.ram_available = readAvailRAM();
    snap.cpu_cores_available = readCPUCount();
    snap.cpu_utilization = static_cast<float>(readCPUUtilization(prev_cpu_load_));
    snap.timestamp_sec = std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return snap;
}

#endif

} // namespace oraculo
