#pragma once

#include <string>
#include <memory>
#include <functional>
#include <cmath>
#include <vector>
#include "Types.hpp"

namespace oraculo {

struct PerplexityResult {
    double perplexity{0.0};
    double cross_entropy{0.0};
    int64_t total_tokens{0};
    int64_t processed_tokens{0};
    std::string error_msg;
    bool valid{false};
};

struct ChatMessage {
    std::string role;   // "system", "user", "assistant"
    std::string content;
};

class ModelBackend {
public:
    virtual ~ModelBackend() = default;

    virtual bool load(const std::string& path) = 0;
    virtual void unload() = 0;
    virtual bool is_loaded() const = 0;

    // Load a multimodal projector (mmproj) for vision-language models.
    // Default implementation returns false (not supported).
    // Override context size before load (default implementation is a no-op).
    virtual void set_ctx_size(uint32_t /*ctx_size*/) {}

    virtual bool load_mmproj(const std::string& mmproj_path);

    // Apply chat template to messages (e.g. ChatML, Llama format).
    // Returns the formatted prompt string. Default returns empty (use fallback).
    virtual std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                             bool add_ass);

    virtual std::string infer(const std::string& prompt, int max_tokens = 256) = 0;

    // Generate a text embedding vector.
    // Returns empty vector if not supported by the backend.
    virtual std::vector<float> embed(const std::string& text);

    // Streaming inference — calls on_token for each generated piece.
    // Default implementation calls infer() then invokes on_token once with the full result.
    virtual void infer_stream(const std::string& prompt,
                              std::function<void(const std::string&)> on_token,
                              int max_tokens = 256,
                              double temperature = 0.7,
                              double top_p = 0.9,
                              double repeat_penalty = 1.1);

    // Perplexity evaluation on a text dataset.
    // Default returns "not available" for backends without real inference.
    virtual PerplexityResult perplexity(const std::string& text);

    virtual float evaluate(const std::string& prompt) = 0;

    virtual ModelMetrics metrics() const = 0;
    virtual std::string architecture() const = 0;
    virtual size_t vocab_size() const = 0;
    virtual size_t context_length() const = 0;

    virtual MemoryBytes memory_usage() const = 0;
    virtual bool offload_layers(size_t n) = 0;

    static std::unique_ptr<ModelBackend> create(const std::string& type);
};

// Minimal GGUF header parser — reads metadata without loading the model
struct GGUFFile {
    std::string path;
    std::string architecture_name;
    uint64_t parameter_count{0};
    uint64_t block_count{0};
    size_t context_length{0};
    MemoryBytes file_size{0};
    std::string precision;
    std::vector<std::pair<std::string, std::string>> metadata;
    bool valid{false};
    std::string error_msg;

    ModelMetrics to_metrics() const;
};

GGUFFile read_gguf_header(const std::string& path);

// Compute the optimal number of GPU layers given model specs and available VRAM.
// Returns -1 (all layers) if VRAM can hold the full model, 0 if no GPU available,
// or a positive count for partial offload.
int compute_optimal_gpu_layers(MemoryBytes model_size, uint64_t total_layers,
                                MemoryBytes vram_available,
                                double vram_reserve_ratio = 0.15);

} // namespace oraculo
