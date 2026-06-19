#include "core/ModelBackend.hpp"
#include "core/CudaBackend.hpp"
#include "core/Logger.hpp"
#include <fstream>
#include <vector>
#include <cstring>
#include <sstream>
#include <algorithm>

namespace oraculo {

int compute_optimal_gpu_layers(MemoryBytes model_size, uint64_t total_layers,
                                MemoryBytes vram_available, double vram_reserve_ratio)
{
    if (vram_available == 0 || total_layers == 0) return 0;

    MemoryBytes reserved = static_cast<MemoryBytes>(vram_available * vram_reserve_ratio);
    MemoryBytes usable_vram = (vram_available > reserved) ? vram_available - reserved : 0;

    if (model_size <= usable_vram) {
        LOG_DEBUG("GPU offload: model fits entirely (%.1f MB < %.1f MB)",
                  model_size / (1024.0 * 1024.0), usable_vram / (1024.0 * 1024.0));
        return -1; // all layers
    }

    // Rough estimate: embedding + output ~= 20% of model size
    MemoryBytes per_layer = (model_size * 8 / 10) / std::max(total_layers, 1ULL);
    if (per_layer == 0) return 0;

    int layers = static_cast<int>(usable_vram / per_layer);
    layers = std::max(0, std::min(layers, static_cast<int>(total_layers)));

    LOG_DEBUG("GPU offload: %.1f MB VRAM -> %d/%llu layers (%.1f MB each)",
              usable_vram / (1024.0 * 1024.0), layers,
              (unsigned long long)total_layers,
              per_layer / (1024.0 * 1024.0));
    return layers;
}

// ─── minimal GGUF reader ────────────────────────────────────────────────────
//
// GGUF format (little-endian):
//   - magic:        "GGUF" (0x46554747)
//   - version:      uint32_t
//   - tensor_count: uint64_t
//   - metadata_kv_count: uint64_t
//   - metadata_kv[]: key-value pairs

static uint32_t read_u32(std::ifstream& f) {
    uint32_t v;
    f.read(reinterpret_cast<char*>(&v), sizeof(v));
    return v;
}

static uint64_t read_u64(std::ifstream& f) {
    uint64_t v;
    f.read(reinterpret_cast<char*>(&v), sizeof(v));
    return v;
}

static float read_f32(std::ifstream& f) {
    float v;
    f.read(reinterpret_cast<char*>(&v), sizeof(v));
    return v;
}

static std::string read_string(std::ifstream& f) {
    uint64_t len = read_u64(f);
    std::string s(len, '\0');
    f.read(s.data(), len);
    return s;
}

GGUFFile read_gguf_header(const std::string& path) {
    GGUFFile info;
    info.path = path;

    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) {
        info.error_msg = "Cannot open file";
        return info;
    }

    // File size
    f.seekg(0, std::ios::end);
    info.file_size = static_cast<MemoryBytes>(f.tellg());
    f.seekg(0, std::ios::beg);

    // Magic
    char magic[4];
    f.read(magic, 4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        info.error_msg = "Not a GGUF file (bad magic)";
        return info;
    }

    uint32_t version = read_u32(f);
    if (version > 3) {
        info.error_msg = "Unsupported GGUF version: " + std::to_string(version);
        return info;
    }

    /*uint64_t tensor_count =*/ read_u64(f); // skip
    uint64_t kv_count = read_u64(f);

    // Read metadata KV pairs
    for (uint64_t i = 0; i < kv_count && f.good(); ++i) {
        auto key = read_string(f);
        uint32_t type = read_u32(f);

        std::string val_str;

        switch (type) {
            case 0: { // uint8
                uint8_t v;
                f.read(reinterpret_cast<char*>(&v), 1);
                val_str = std::to_string(v);
                break;
            }
            case 1: { // int8
                int8_t v;
                f.read(reinterpret_cast<char*>(&v), 1);
                val_str = std::to_string(v);
                break;
            }
            case 2: { // uint16
                uint16_t v;
                f.read(reinterpret_cast<char*>(&v), sizeof(v));
                val_str = std::to_string(v);
                break;
            }
            case 3: { // int16
                int16_t v;
                f.read(reinterpret_cast<char*>(&v), sizeof(v));
                val_str = std::to_string(v);
                break;
            }
            case 4: { // uint32
                val_str = std::to_string(read_u32(f));
                break;
            }
            case 5: { // int32
                int32_t v;
                f.read(reinterpret_cast<char*>(&v), sizeof(v));
                val_str = std::to_string(v);
                break;
            }
            case 6: { // float32
                val_str = std::to_string(read_f32(f));
                break;
            }
            case 7: { // bool
                uint8_t v;
                f.read(reinterpret_cast<char*>(&v), 1);
                val_str = v ? "true" : "false";
                break;
            }
            case 8: { // string
                val_str = read_string(f);
                break;
            }
            case 9: { // array
                uint32_t arr_type = read_u32(f);
                uint64_t arr_len = read_u64(f);
                std::ostringstream oss;
                oss << "[";
                for (uint64_t j = 0; j < arr_len; ++j) {
                    if (j > 0) oss << ", ";
                    switch (arr_type) {
                        case 4: oss << read_u32(f); break;
                        case 5: { int32_t v; f.read(reinterpret_cast<char*>(&v), 4); oss << v; break; }
                        case 6: oss << read_f32(f); break;
                        case 8: oss << read_string(f); break;
                        default: oss << "?"; break;
                    }
                }
                oss << "]";
                val_str = oss.str();
                break;
            }
            default: {
                // unknown type — skip by reading 0 bytes
                break;
            }
        }

        info.metadata.push_back({key, val_str});

        // Extract known fields
        if (key == "general.architecture")       info.architecture_name = val_str;
        if (key == "general.file_type")           info.precision = val_str;
        if (key == "llama.block_count")            info.block_count = std::stoull(val_str);
        if (key == "gemma2.block_count")           info.block_count = std::stoull(val_str);
        if (key == "qwen2.block_count")            info.block_count = std::stoull(val_str);
        if (key == "qwen3.block_count")            info.block_count = std::stoull(val_str);
        if (key == "qwen35.block_count")           info.block_count = std::stoull(val_str);
        if (key == "llama.context_length")        info.context_length = static_cast<size_t>(std::stoull(val_str));
    }

    info.valid = true;

    // Estimate parameter count from file size
    // Rough: params = file_size / (bytes_per_param)
    // FP32 = 4 bytes/param, FP16 = 2, INT8 = 1, INT4 = 0.5
    double bytes_per_param = 2.0; // default FP16
    if (!info.precision.empty()) {
        int ft = std::stoi(info.precision);
        // GGUF file types: 0=FP32, 1=FP16, 2=Q4_0, 3=Q4_1, ...
        if (ft == 0) bytes_per_param = 4.0;
        else if (ft == 1) bytes_per_param = 2.0;
        else if (ft == 2 || ft == 3) bytes_per_param = 0.5;
        else if (ft >= 10) bytes_per_param = 0.5; // IQ types
    }
    info.parameter_count = static_cast<uint64_t>(
        static_cast<double>(info.file_size) / bytes_per_param);

    return info;
}

ModelMetrics GGUFFile::to_metrics() const {
    ModelMetrics m;
    m.model_name = architecture_name;
    m.parameter_count = parameter_count;
    m.layer_count = block_count > 0 ? block_count : 1;
    m.model_size_bytes = file_size;
    return m;
}

// ─── CpuBackend ─────────────────────────────────────────────────────────────

class CpuBackend : public ModelBackend {
public:
    bool load(const std::string& path) override {
        info_ = read_gguf_header(path);
        loaded_ = info_.valid;
        return loaded_;
    }

    void unload() override {
        loaded_ = false;
        info_ = {};
    }

    bool is_loaded() const override { return loaded_; }

    std::string infer(const std::string& prompt, int max_tokens) override {
        return "[CPU backend] Inference not available without llama.cpp. "
               "Model: " + info_.architecture_name +
               " (" + std::to_string(info_.parameter_count / 1000000) + "M params)";
    }

    void infer_stream(const std::string& prompt,
                      std::function<void(const std::string&)> on_token,
                      int max_tokens,
                      double /*temperature*/ = 0.7,
                      double /*top_p*/ = 0.9,
                      double /*repeat_penalty*/ = 1.1) override {
        std::string full = infer(prompt, max_tokens);
        // Stream word-by-word for realistic SSE feel
        std::istringstream stream(full);
        std::string word;
        while (stream >> word) {
            on_token(word + " ");
        }
    }

    float evaluate(const std::string& prompt) override {
        return 0.0f;
    }

    ModelMetrics metrics() const override {
        return info_.to_metrics();
    }

    std::string architecture() const override {
        return info_.architecture_name;
    }

    size_t vocab_size() const override { return 0; }
    size_t context_length() const override { return info_.context_length; }

    MemoryBytes memory_usage() const override {
        return info_.file_size;
    }

    bool offload_layers(size_t /*n*/) override { return true; }

private:
    GGUFFile info_;
    bool loaded_{false};
};

// ─── Default mmproj ─────────────────────────────────────────────────────────

bool ModelBackend::load_mmproj(const std::string&) {
    return false;
}

// ─── Default perplexity ─────────────────────────────────────────────────────

PerplexityResult ModelBackend::perplexity(const std::string&) {
    PerplexityResult r;
    r.error_msg = "Perplexity not available for this backend (requires llama.cpp)";
    return r;
}

// ─── Default embed ───────────────────────────────────────────────────────────

std::vector<float> ModelBackend::embed(const std::string& /*text*/) {
    // Default: not supported — returns empty vector
    return {};
}

// ─── Default apply_chat_template ─────────────────────────────────────────────

std::string ModelBackend::apply_chat_template(const std::vector<ChatMessage>& messages,
                                               bool add_ass) {
    // Simple fallback: User:/Assistant: format
    std::string prompt;
    for (const auto& msg : messages) {
        if (msg.role == "system") {
            prompt = msg.content + "\n\n" + prompt;
        } else if (msg.role == "user") {
            prompt += "User: " + msg.content + "\n";
        } else if (msg.role == "assistant") {
            prompt += "Assistant: " + msg.content + "\n";
        }
    }
    if (add_ass) {
        prompt += "Assistant: ";
    }
    return prompt;
}

// ─── Default infer_stream ────────────────────────────────────────────────────

void ModelBackend::infer_stream(const std::string& prompt,
                                std::function<void(const std::string&)> on_token,
                                int max_tokens,
                                double /*temperature*/,
                                double /*top_p*/,
                                double /*repeat_penalty*/) {
    std::string result = infer(prompt, max_tokens);
    if (!result.empty()) {
        on_token(result);
    }
}

// ─── factory ────────────────────────────────────────────────────────────────

#ifdef ORACULO_LLAMA
std::unique_ptr<ModelBackend> create_llama_backend();
#endif

std::unique_ptr<ModelBackend> ModelBackend::create(const std::string& type) {
    if (type == "cpu" || type == "gguf") {
        return std::make_unique<CpuBackend>();
    }
#ifdef ORACULO_LLAMA
    if (type == "llama") {
        return create_llama_backend();
    }
#endif
    if (type == "cuda") {
        return std::make_unique<CudaBackend>();
    }
    return nullptr;
}

} // namespace oraculo
