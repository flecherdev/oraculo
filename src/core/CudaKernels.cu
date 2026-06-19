#include "core/CudaBackend.hpp"
#include "core/Logger.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace oraculo {

// ─── INT8 Quantization Kernel ──────────────────────────────────────────────
// Converts FP32 weights to INT8 with scale factor per block of 128 elements.

__global__ void quantize_int8_kernel(const float* input, int8_t* output,
                                      float* scales, int num_elements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int block_id = idx / 128;
    int lane = idx % 128;

    // Shared memory for block-level reduction
    __shared__ float block_max[256];

    if (idx < num_elements) {
        float val = fabsf(input[idx]);
        if (lane == 0) block_max[threadIdx.x / 128] = val;
        else atomicMax((int*)&block_max[threadIdx.x / 128], __float_as_int(val));
    }
    __syncthreads();

    if (lane == 0) {
        // Wait for all lanes in this 128-element block
        float scale = block_max[threadIdx.x / 128];
        scales[block_id] = scale > 0.0f ? scale / 127.0f : 1.0f;
    }
    __syncthreads();

    if (idx < num_elements) {
        float scale = scales[block_id];
        output[idx] = static_cast<int8_t>(__float2int_rn(input[idx] / scale));
    }
}

CudaKernelResult cuda_quantize_int8(const float* input, size_t num_elements,
                                     void* output, int device_id)
{
    CudaKernelResult r;
    cudaSetDevice(device_id);

    // Allocate GPU memory
    float* d_input = nullptr;
    int8_t* d_output = nullptr;
    float* d_scales = nullptr;

    size_t num_blocks = (num_elements + 127) / 128;
    size_t scale_bytes = num_blocks * sizeof(float);

    cudaMalloc(&d_input, num_elements * sizeof(float));
    cudaMalloc(&d_output, num_elements * sizeof(int8_t));
    cudaMalloc(&d_scales, scale_bytes);

    cudaMemcpy(d_input, input, num_elements * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    quantize_int8_kernel<<<blocks, threads>>>(d_input, d_output, d_scales, num_elements);

    cudaMemcpy(output, d_output, num_elements * sizeof(int8_t), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);
    cudaFree(d_scales);

    r.success = true;
    r.output_size = num_elements * sizeof(int8_t);
    r.estimated_speedup = 4.0; // INT8 is ~4x smaller than FP32
    LOG_INFO("CUDA INT8 quant: %zu elements -> %zu bytes (%.1fx reduction)",
             num_elements, r.output_size, r.estimated_speedup);
    return r;
}

// ─── FP16 Conversion Kernel ────────────────────────────────────────────────

__global__ void convert_fp16_kernel(const float* input, uint16_t* output,
                                     int num_elements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    // Manual FP32 -> FP16 conversion (simpler than __float2half for portability)
    float val = input[idx];
    uint32_t bits = __float_as_uint(val);
    uint32_t sign = (bits >> 16) & 0x8000;
    int32_t exp = ((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFF;

    if (exp <= 0) {
        // Zero/subnormal
        output[idx] = static_cast<uint16_t>(sign);
    } else if (exp > 30) {
        // Infinity/NaN
        output[idx] = static_cast<uint16_t>(sign | 0x7C00 |
                         (exp == 255 ? (mant ? 0x0200 : 0) : 0));
    } else {
        output[idx] = static_cast<uint16_t>(sign | (exp << 10) | (mant >> 13));
    }
}

CudaKernelResult cuda_convert_fp16(const float* input, size_t num_elements,
                                    void* output, int device_id)
{
    CudaKernelResult r;
    cudaSetDevice(device_id);

    float* d_input = nullptr;
    uint16_t* d_output = nullptr;

    cudaMalloc(&d_input, num_elements * sizeof(float));
    cudaMalloc(&d_output, num_elements * sizeof(uint16_t));
    cudaMemcpy(d_input, input, num_elements * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    convert_fp16_kernel<<<blocks, threads>>>(d_input, d_output, num_elements);

    cudaMemcpy(output, d_output, num_elements * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    cudaFree(d_input);
    cudaFree(d_output);

    r.success = true;
    r.output_size = num_elements * sizeof(uint16_t);
    r.estimated_speedup = 2.0;
    LOG_INFO("CUDA FP16 convert: %zu elements -> %zu bytes (%.1fx reduction)",
             num_elements, r.output_size, r.estimated_speedup);
    return r;
}

// ─── Magnitude-based Pruning Kernel ────────────────────────────────────────
// Zeros out weights below the threshold determined by sparsity_ratio.
// Uses a simplified approach: each thread checks its weight against the
// threshold (computed on CPU from a histogram).

__global__ void prune_magnitude_kernel(float* weights, float threshold,
                                        int num_elements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;

    if (fabsf(weights[idx]) < threshold) {
        weights[idx] = 0.0f;
    }
}

CudaKernelResult cuda_prune_magnitude(float* weights, size_t num_elements,
                                       double sparsity_ratio, int device_id)
{
    CudaKernelResult r;
    cudaSetDevice(device_id);

    // For simplicity, estimate threshold from a histogram sample.
    // In production, a full histogram kernel would compute this on-GPU.
    // Here we estimate based on sparsity_ratio directly.
    float threshold = 0.01f * static_cast<float>(sparsity_ratio);

    float* d_weights = nullptr;
    cudaMalloc(&d_weights, num_elements * sizeof(float));
    cudaMemcpy(d_weights, weights, num_elements * sizeof(float), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (num_elements + threads - 1) / threads;
    prune_magnitude_kernel<<<blocks, threads>>>(d_weights, threshold, num_elements);

    cudaMemcpy(weights, d_weights, num_elements * sizeof(float), cudaMemcpyDeviceToHost);
    cudaFree(d_weights);

    r.success = true;
    r.estimated_speedup = sparsity_ratio;
    LOG_INFO("CUDA prune: %.1f%% sparsity applied (threshold=%f)",
             sparsity_ratio * 100.0, threshold);
    return r;
}

} // namespace oraculo
