#pragma once

#include <string>
#include <functional>
#include "core/ModelBackend.hpp"
#include "core/Types.hpp"

namespace oraculo {

// Runtime NVIDIA GPU detection (uses dlopen of NVML — no compile-time dep)
bool detectNvidiaGPU();
int nvidiaDeviceCount();

struct CudaKernelResult {
    bool success{false};
    std::string error_msg;
    MemoryBytes output_size{0};
    double estimated_speedup{0.0};
};

// ─── CUDA Kernel Launchers (only with ORACULO_CUDA) ────────────────────────
#ifdef ORACULO_CUDA
CudaKernelResult cuda_quantize_int8(const float* input, size_t num_elements,
                                     void* output, int device_id = 0);
CudaKernelResult cuda_convert_fp16(const float* input, size_t num_elements,
                                    void* output, int device_id = 0);
CudaKernelResult cuda_prune_magnitude(float* weights, size_t num_elements,
                                       double sparsity_ratio, int device_id = 0);
#endif

// ─── Cuda Backend (always available, stub when no CUDA) ──────────────────

class CudaBackend : public ModelBackend {
public:
    explicit CudaBackend(int device_id = 0);
    ~CudaBackend() override;

    bool load(const std::string& path) override;
    void unload() override;
    bool is_loaded() const override;

    std::string infer(const std::string& prompt, int max_tokens = 256) override;
    void infer_stream(const std::string& prompt,
                      std::function<void(const std::string&)> on_token,
                      int max_tokens,
                      double temperature = 0.7,
                      double top_p = 0.9,
                      double repeat_penalty = 1.1) override;
    float evaluate(const std::string& prompt) override;

    ModelMetrics metrics() const override;
    std::string architecture() const override;
    size_t vocab_size() const override;
    size_t context_length() const override;

    MemoryBytes memory_usage() const override;
    bool offload_layers(size_t n) override;

    // CUDA-specific queries (work without ORACULO_CUDA via NVML dlopen)
    int deviceId() const { return device_id_; }
    MemoryBytes deviceMemoryTotal() const;
    MemoryBytes deviceMemoryFree() const;
    std::string deviceName() const;

private:
    int device_id_{0};
    GGUFFile info_;
    bool loaded_{false};
};

} // namespace oraculo
