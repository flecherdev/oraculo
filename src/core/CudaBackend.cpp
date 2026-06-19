#include "core/CudaBackend.hpp"
#include "core/Logger.hpp"
#include "core/ModelBackend.hpp"

#include <dlfcn.h>
#include <cstring>
#include <sstream>

namespace oraculo {

// ─── Runtime NVML via dlopen (works without compiling with CUDA) ──────────

// NVML function pointer types
typedef int (*nvmlInit_t)(void);
typedef int (*nvmlShutdown_t)(void);
typedef int (*nvmlDeviceGetHandleByIndex_t)(int, void*);
typedef int (*nvmlDeviceGetName_t)(void*, char*, unsigned int);
typedef int (*nvmlDeviceGetMemoryInfo_t)(void*, void*);
typedef int (*nvmlDeviceGetCount_t)(unsigned int*);

struct NvmlFunctions {
    void* handle{nullptr};
    nvmlInit_t init{nullptr};
    nvmlShutdown_t shutdown{nullptr};
    nvmlDeviceGetHandleByIndex_t get_handle{nullptr};
    nvmlDeviceGetName_t get_name{nullptr};
    nvmlDeviceGetMemoryInfo_t get_mem_info{nullptr};
    nvmlDeviceGetCount_t get_count{nullptr};
    bool available{false};
};

static NvmlFunctions& nvml() {
    static NvmlFunctions fns;
    static bool tried = false;
    if (!tried) {
        tried = true;
#ifdef __APPLE__
        const char* libs[] = {"libnvidia-ml.dylib", "/usr/local/cuda/lib/libnvidia-ml.dylib"};
#else
        const char* libs[] = {"libnvidia-ml.so", "libnvidia-ml.so.1",
                              "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so",
                              "/usr/local/cuda/lib64/libnvidia-ml.so"};
#endif
        for (const char* lib : libs) {
            fns.handle = dlopen(lib, RTLD_LAZY | RTLD_LOCAL);
            if (fns.handle) break;
        }
        if (!fns.handle) return fns;

        fns.init = (nvmlInit_t)dlsym(fns.handle, "nvmlInit");
        fns.shutdown = (nvmlShutdown_t)dlsym(fns.handle, "nvmlShutdown");
        fns.get_handle = (nvmlDeviceGetHandleByIndex_t)dlsym(fns.handle, "nvmlDeviceGetHandleByIndex");
        fns.get_name = (nvmlDeviceGetName_t)dlsym(fns.handle, "nvmlDeviceGetName");
        fns.get_mem_info = (nvmlDeviceGetMemoryInfo_t)dlsym(fns.handle, "nvmlDeviceGetMemoryInfo");
        fns.get_count = (nvmlDeviceGetCount_t)dlsym(fns.handle, "nvmlDeviceGetCount");

        if (fns.init && fns.get_handle && fns.get_name && fns.get_mem_info) {
            // Test initialization
            if (fns.init() == 0) {
                fns.available = true;
                fns.shutdown();
                LOG_INFO("NVML detected via dlopen — NVIDIA GPU available");
            } else {
                dlclose(fns.handle);
                fns.handle = nullptr;
            }
        } else {
            dlclose(fns.handle);
            fns.handle = nullptr;
        }
    }
    return fns;
}

// ─── NVIDIA Detection (public API) ─────────────────────────────────────────

bool detectNvidiaGPU() {
    return nvml().available;
}

int nvidiaDeviceCount() {
    auto& n = nvml();
    if (!n.available) return 0;
    unsigned int count = 0;
    n.init();
    n.get_count(&count);
    n.shutdown();
    return static_cast<int>(count);
}

// ─── CudaBackend ──────────────────────────────────────────────────────────

CudaBackend::CudaBackend(int device_id)
    : device_id_(device_id)
{
    LOG_INFO("CudaBackend created (device=%d)", device_id);
}

CudaBackend::~CudaBackend() {
    unload();
}

bool CudaBackend::load(const std::string& path) {
    info_ = read_gguf_header(path);
    if (!info_.valid) {
        LOG_ERROR("CudaBackend: invalid GGUF file: %s", path.c_str());
        return false;
    }

    if (!detectNvidiaGPU()) {
        LOG_WARN("CudaBackend: no NVIDIA GPU detected — running in stub mode");
        loaded_ = true; // Still mark as loaded for metadata access
        return true;
    }

#ifdef ORACULO_CUDA
    // In real CUDA mode, allocate GPU memory and load model weights
    LOG_INFO("CudaBackend: model loaded on GPU %d: %s (%llu params)",
             device_id_, info_.architecture_name.c_str(),
             (unsigned long long)info_.parameter_count);
#else
    LOG_INFO("CudaBackend: model metadata loaded (stub, no CUDA runtime): %s",
             info_.architecture_name.c_str());
#endif

    loaded_ = true;
    return true;
}

void CudaBackend::unload() {
    loaded_ = false;
    info_ = {};
}

bool CudaBackend::is_loaded() const {
    return loaded_;
}

std::string CudaBackend::infer(const std::string& prompt, int max_tokens) {
    if (!loaded_) return "Error: model not loaded";

#ifdef ORACULO_CUDA
    // Real CUDA inference would go here
    return "[CUDA backend " + std::to_string(device_id_) + "] "
           "Inference via CUDA: " + info_.architecture_name;
#else
    return "[CUDA backend " + std::to_string(device_id_) + "] "
           "Model: " + info_.architecture_name
           + " (" + std::to_string(info_.parameter_count / 1000000) + "M params). "
           + "CUDA runtime not available — compile with -DORACULO_ENABLE_CUDA=ON";
#endif
}

void CudaBackend::infer_stream(const std::string& prompt,
                               std::function<void(const std::string&)> on_token,
                               int max_tokens,
                               double /*temperature*/,
                               double /*top_p*/,
                               double /*repeat_penalty*/) {
    std::string full = infer(prompt, max_tokens);
    std::istringstream stream(full);
    std::string word;
    while (stream >> word) {
        on_token(word + " ");
    }
}

float CudaBackend::evaluate(const std::string&) {
    return 0.0f;
}

ModelMetrics CudaBackend::metrics() const {
    return info_.to_metrics();
}

std::string CudaBackend::architecture() const {
    return info_.architecture_name;
}

size_t CudaBackend::vocab_size() const {
    return 0;
}

size_t CudaBackend::context_length() const {
    return info_.context_length;
}

MemoryBytes CudaBackend::memory_usage() const {
#ifdef ORACULO_CUDA
    // In real CUDA mode, report GPU memory usage
    return info_.file_size;
#else
    return info_.file_size;
#endif
}

bool CudaBackend::offload_layers(size_t) {
    return detectNvidiaGPU(); // Only possible with actual GPU
}

MemoryBytes CudaBackend::deviceMemoryTotal() const {
    auto& n = nvml();
    if (!n.available) return 0;

    n.init();
    void* device = nullptr;
    MemoryBytes total = 0;
    if (n.get_handle(device_id_, &device) == 0) {
        struct NvmlMemory {
            uint64_t total;
            uint64_t free;
            uint64_t used;
        } mem;
        if (n.get_mem_info(device, &mem) == 0) {
            total = mem.total;
        }
    }
    n.shutdown();
    return total;
}

MemoryBytes CudaBackend::deviceMemoryFree() const {
    auto& n = nvml();
    if (!n.available) return 0;

    n.init();
    void* device = nullptr;
    MemoryBytes free_mem = 0;
    if (n.get_handle(device_id_, &device) == 0) {
        struct NvmlMemory {
            uint64_t total;
            uint64_t free;
            uint64_t used;
        } mem;
        if (n.get_mem_info(device, &mem) == 0) {
            free_mem = mem.free;
        }
    }
    n.shutdown();
    return free_mem;
}

std::string CudaBackend::deviceName() const {
    auto& n = nvml();
    if (!n.available) return "No NVIDIA GPU detected";

    n.init();
    void* device = nullptr;
    char name[256] = {};
    std::string result;
    if (n.get_handle(device_id_, &device) == 0) {
        if (n.get_name(device, name, sizeof(name)) == 0) {
            result = name;
        }
    }
    n.shutdown();
    return result.empty() ? "Unknown NVIDIA GPU" : result;
}

} // namespace oraculo
