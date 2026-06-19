#include "core/BenchmarkRunner.hpp"
#include "core/Logger.hpp"
#include <iostream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <chrono>

namespace oraculo {

BenchmarkRunner::BenchmarkRunner(const std::string& model_path, int iterations)
    : model_path_(model_path), iterations_(std::max(1, iterations))
{
    report_.model_path = model_path;
}

bool BenchmarkRunner::run() {
    // 1. Read GGUF header
    auto gguf = read_gguf_header(model_path_);
    if (!gguf.valid) {
        LOG_ERROR("Cannot read GGUF header: %s", gguf.error_msg.c_str());
        return false;
    }

    report_.architecture = gguf.architecture_name;
    report_.parameter_count = gguf.parameter_count;
    report_.block_count = gguf.block_count;
    report_.file_size = gguf.file_size;
    report_.precision = gguf.precision;
    report_.num_iterations = iterations_;

    LOG_INFO("Model: %s | %luM params | %lu blocks | %s",
             report_.architecture.c_str(),
             report_.parameter_count / 1000000,
             report_.block_count,
             report_.precision.c_str());

    // 2. Create backend (cpu backend reads GGUF metadata without loading into RAM)
    auto backend = ModelBackend::create("cpu");
    if (!backend) {
        LOG_ERROR("Failed to create model backend");
        return false;
    }

    if (!backend->load(model_path_)) {
        LOG_ERROR("Failed to load model: %s", model_path_.c_str());
        return false;
    }

    // 3. Warm-up
    LOG_INFO("Warming up...");
    for (int w = 0; w < 2; ++w) {
        backend->evaluate("warmup");
    }

    // 4. Profile iterations
    double total_ms = 0.0;
    for (int i = 0; i < iterations_; ++i) {
        auto start = std::chrono::steady_clock::now();

        size_t prompt_len = 32 + i;
        std::string prompt(prompt_len, 'x');
        backend->evaluate(prompt);

        auto end = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double, std::milli>(end - start).count();

        total_ms += elapsed;

        ProfileSample ps;
        ps.layer_name = "full_model";
        ps.inference_ms = elapsed;
        ps.memory_used = backend->memory_usage();
        report_.profile_samples.push_back(ps);

        LOG_DEBUG("Iteration %d: %.2f ms", i + 1, elapsed);
    }

    report_.total_latency_ms = total_ms;
    report_.avg_latency_ms = total_ms / iterations_;

    // 5. Estimate per-layer breakdown
    estimateLayerBreakdown(gguf);

    LOG_INFO("Benchmark complete: %.2f ms avg (%d iterations)",
             report_.avg_latency_ms, iterations_);
    return true;
}

void BenchmarkRunner::estimateLayerBreakdown(const GGUFFile& info) {
    uint64_t n = info.block_count;
    if (n == 0) {
        // Single layer = whole model
        BenchmarkLayerResult layer;
        layer.layer_index = 0;
        layer.layer_name = "full_model";
        layer.latency_ms = report_.avg_latency_ms;
        layer.memory_bytes = info.file_size;
        layer.param_ratio = 1.0;
        report_.layers.push_back(layer);
        return;
    }

    // Estimate per-layer: split total evenly, with small overhead for embedding/output
    double embed_ratio = 0.02; // 2% for embeddings
    double output_ratio = 0.01; // 1% for output
    double per_layer_ratio = (1.0 - embed_ratio - output_ratio) / n;

    // Embedding layer
    {
        BenchmarkLayerResult layer;
        layer.layer_index = 0;
        layer.layer_name = "embedding";
        layer.latency_ms = report_.avg_latency_ms * embed_ratio;
        layer.memory_bytes = static_cast<MemoryBytes>(info.file_size * embed_ratio);
        layer.param_ratio = embed_ratio;
        report_.layers.push_back(layer);
    }

    // Per-block layers
    for (uint64_t i = 0; i < n; ++i) {
        BenchmarkLayerResult layer;
        layer.layer_index = static_cast<uint32_t>(i + 1);
        layer.layer_name = "layer_" + std::to_string(i);
        layer.latency_ms = report_.avg_latency_ms * per_layer_ratio;
        layer.memory_bytes = static_cast<MemoryBytes>(info.file_size * per_layer_ratio);
        layer.param_ratio = per_layer_ratio;
        report_.layers.push_back(layer);
    }

    // Output layer
    {
        BenchmarkLayerResult layer;
        layer.layer_index = static_cast<uint32_t>(n + 1);
        layer.layer_name = "output";
        layer.latency_ms = report_.avg_latency_ms * output_ratio;
        layer.memory_bytes = static_cast<MemoryBytes>(info.file_size * output_ratio);
        layer.param_ratio = output_ratio;
        report_.layers.push_back(layer);
    }
}

// ─── CSV export ──────────────────────────────────────────────────────────────

std::string BenchmarkReport::toCSV() const {
    std::ostringstream csv;

    // Metadata header
    csv << "# oraculo benchmark report\n";
    csv << "# model: " << model_path << "\n";
    csv << "# architecture: " << architecture << "\n";
    csv << "# parameters: " << parameter_count << "\n";
    csv << "# blocks: " << block_count << "\n";
    csv << "# precision: " << precision << "\n";
    csv << "# file_size_mb: " << (file_size / (1024.0 * 1024.0)) << "\n";
    csv << "# iterations: " << num_iterations << "\n";
    csv << "# total_latency_ms: " << total_latency_ms << "\n";
    csv << "# avg_latency_ms: " << avg_latency_ms << "\n";
    csv << "#\n";

    // Per-iteration samples
    csv << "## Per-iteration samples\n";
    csv << "iteration,latency_ms,memory_bytes\n";
    for (size_t i = 0; i < profile_samples.size(); ++i) {
        csv << (i + 1) << ","
            << profile_samples[i].inference_ms << ","
            << profile_samples[i].memory_used << "\n";
    }

    // Per-layer breakdown
    csv << "\n## Per-layer breakdown (estimated)\n";
    csv << "layer_index,layer_name,latency_ms,memory_bytes,param_ratio\n";
    for (const auto& l : layers) {
        csv << l.layer_index << ","
            << l.layer_name << ","
            << l.latency_ms << ","
            << l.memory_bytes << ","
            << l.param_ratio << "\n";
    }

    return csv.str();
}

void BenchmarkReport::printSummary() const {
    std::cout << "\n=== Benchmark Report ===\n";
    std::cout << "Model:      " << architecture << "\n";
    std::cout << "Parameters: " << (parameter_count / 1000000) << "M\n";
    std::cout << "Blocks:     " << block_count << "\n";
    std::cout << "Precision:  " << precision << "\n";
    std::cout << "File size:  " << (file_size / (1024.0 * 1024.0)) << " MB\n";
    std::cout << "Iterations: " << num_iterations << "\n";
    std::cout << "Avg latency: " << avg_latency_ms << " ms\n";

    if (!layers.empty()) {
        std::cout << "\n--- Per-Layer Breakdown ---\n";
        std::cout << std::left
                  << std::setw(6) << "Idx"
                  << std::setw(18) << "Layer"
                  << std::setw(14) << "Latency (ms)"
                  << std::setw(14) << "Memory (MB)"
                  << "\n"
                  << std::string(52, '-') << "\n";
        for (const auto& l : layers) {
            std::cout << std::left
                      << std::setw(6) << l.layer_index
                      << std::setw(18) << l.layer_name
                      << std::setw(14) << l.latency_ms
                      << std::setw(14) << (l.memory_bytes / (1024.0 * 1024.0))
                      << "\n";
        }
    }
    std::cout << std::endl;
}

} // namespace oraculo
