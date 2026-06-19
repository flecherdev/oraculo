#include "core/ModelBackend.hpp"
#include "core/Logger.hpp"
#include <llama.h>
#include <mtmd.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <mach/mach.h>
#elif defined(__linux__)
#include <sys/sysinfo.h>
#endif

namespace oraculo {

class LlamaBackend : public ModelBackend {
public:
    LlamaBackend()  { llama_backend_init(); }
    ~LlamaBackend() override { unload(); llama_backend_free(); }

    bool load(const std::string& path) override {
        return load(path, -1, n_ctx_);
    }

    void unload() override {
        if (mmproj_ctx_) { mtmd_free(mmproj_ctx_); mmproj_ctx_ = nullptr; }
        if (ctx_)  { llama_free(ctx_);  ctx_ = nullptr; }
        if (model_) { llama_model_free(model_); model_ = nullptr; }
        loaded_ = false;
        n_ctx_pos_ = 0;
        mmproj_path_.clear();
        LOG_INFO("Model unloaded");
    }

    static MemoryBytes getFreeSystemMemory() {
#if defined(__APPLE__)
        vm_size_t page_size;
        host_page_size(mach_host_self(), &page_size);
        vm_statistics64_data_t vm_stats;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64,
                              (host_info64_t)&vm_stats, &count) == KERN_SUCCESS) {
            return static_cast<MemoryBytes>(vm_stats.free_count) * page_size
                 + static_cast<MemoryBytes>(vm_stats.inactive_count) * page_size;
        }
#elif defined(__linux__)
        struct sysinfo si;
        if (sysinfo(&si) == 0) {
            return si.freeram * si.mem_unit;
        }
#endif
        return 0;
    }

    static int calculateOptimalGPULayers(const std::string& path, uint32_t ctx_size) {
        // Parse GGUF header to get file size and layer count
        auto info = read_gguf_header(path);
        if (!info.valid || info.file_size == 0) {
            return -1;
        }

        uint64_t n_layers = info.block_count > 0 ? info.block_count : 1;
        MemoryBytes model_size = info.file_size;

        // Estimate free memory
        MemoryBytes free_mem = getFreeSystemMemory();
        if (free_mem == 0) {
            return -1; // can't detect, offload all
        }

        // Reserve memory for KV cache + compute buffers
        // KV cache: ~2 * n_ctx * n_embd * sizeof(float16) per layer / 2 (K+V as fp16)
        // Rough estimate: 2 MB per layer per 1K context
        MemoryBytes kv_per_layer = static_cast<MemoryBytes>(ctx_size) * 512; // ~2MB per layer @ 4K ctx
        MemoryBytes kv_total = kv_per_layer * n_layers;
        MemoryBytes compute_buf = static_cast<MemoryBytes>(ctx_size) * 1024 * 16; // ~64MB
        MemoryBytes reserved = kv_total + compute_buf + (256 * 1024 * 1024); // +256MB safety

        if (free_mem <= reserved) {
            LOG_WARN("Free memory (%llu MB) below minimum required (%llu MB). Offloading to CPU only.",
                     (unsigned long long)(free_mem / (1024*1024)),
                     (unsigned long long)(reserved / (1024*1024)));
            return 0;
        }

        MemoryBytes available_for_model = free_mem - reserved;

        // Each layer on GPU uses ~model_size / n_layers * 1.15 (15% overhead for GPU buffers)
        double per_layer_gpu = (static_cast<double>(model_size) / n_layers) * 1.15;

        int max_layers = static_cast<int>(available_for_model / per_layer_gpu);
        if (max_layers < 0) max_layers = 0;
        if (max_layers > static_cast<int>(n_layers)) max_layers = static_cast<int>(n_layers);

        LOG_INFO("Adaptive GPU offload: %llu MB free, %llu MB model (%llu layers), "
                 "~%.0f MB/layer GPU → offloading %d/%llu layers",
                 (unsigned long long)(free_mem / (1024*1024)),
                 (unsigned long long)(model_size / (1024*1024)),
                 (unsigned long long)n_layers,
                 per_layer_gpu / (1024.0 * 1024.0),
                 max_layers,
                 (unsigned long long)n_layers);

        return max_layers;
    }

    bool load(const std::string& path, int gpu_layers, uint32_t ctx_size) {
        unload();

        int effective_gpu = gpu_layers;
        if (effective_gpu == -1) {
            effective_gpu = calculateOptimalGPULayers(path, ctx_size);
        }

        auto mparams = llama_model_default_params();
        mparams.n_gpu_layers = effective_gpu;
        LOG_INFO("Loading model: path=%s, gpu_layers=%d, ctx=%u", path.c_str(), effective_gpu, ctx_size);

        model_ = llama_model_load_from_file(path.c_str(), mparams);
        if (!model_) {
            LOG_ERROR("Failed to load model from %s", path.c_str());
            return false;
        }

        auto cparams = llama_context_default_params();
        cparams.n_ctx = ctx_size;
        cparams.n_batch = std::min(ctx_size, 2048u);
        cparams.offload_kqv = (effective_gpu != 0);
        ctx_ = llama_init_from_model(model_, cparams);
        if (!ctx_) {
            LOG_ERROR("Failed to create context for %s", path.c_str());
            llama_model_free(model_);
            model_ = nullptr;
            return false;
        }

        loaded_ = true;
        model_path_ = path;
        n_ctx_ = ctx_size;
        gpu_layers_ = effective_gpu;
        tokens_.resize(ctx_size);

        // Auto-load mmproj if path was previously set
        if (!mmproj_path_.empty()) {
            auto mparams = mtmd_context_params_default();
            mparams.use_gpu = (effective_gpu != 0);
            mparams.n_threads = 1;
            mmproj_ctx_ = mtmd_init_from_file(mmproj_path_.c_str(), model_, mparams);
            if (!mmproj_ctx_) {
                LOG_WARN("Failed to load mmproj: %s", mmproj_path_.c_str());
            } else {
                LOG_INFO("mmproj loaded: %s", mmproj_path_.c_str());
            }
        }

        auto m = metrics();
        LOG_INFO("Model loaded: %s, %.1fM params, %.1f MB, %d/%llu layers on GPU",
                 m.model_name.c_str(),
                 m.parameter_count / 1000000.0,
                 m.model_size_bytes / (1024.0 * 1024.0),
                 effective_gpu,
                 (unsigned long long)m.layer_count);
        return true;
    }

    bool is_loaded() const override { return loaded_; }

    void set_ctx_size(uint32_t ctx_size) override {
        n_ctx_ = ctx_size;
    }

    std::string apply_chat_template(const std::vector<ChatMessage>& messages,
                                    bool add_ass) override {
        if (!model_) return {};
        const char* tmpl = llama_model_chat_template(model_, nullptr);
        if (!tmpl || !*tmpl) return {};

        std::vector<llama_chat_message> lm(messages.size());
        for (size_t i = 0; i < messages.size(); ++i) {
            lm[i].role = messages[i].role.c_str();
            lm[i].content = messages[i].content.c_str();
        }

        int32_t needed = llama_chat_apply_template(tmpl, lm.data(), lm.size(), add_ass, nullptr, 0);
        if (needed <= 0) return {};

        std::string buf(static_cast<size_t>(needed) + 1, '\0');
        int32_t written = llama_chat_apply_template(tmpl, lm.data(), lm.size(), add_ass,
                                                     buf.data(), static_cast<int32_t>(buf.size()));
        if (written <= 0) return {};
        buf.resize(static_cast<size_t>(written));
        return buf;
    }

    bool load_mmproj(const std::string& mmproj_path) override {
        if (!loaded_) {
            mmproj_path_ = mmproj_path;
            LOG_INFO("mmproj path set, will load on next model load: %s", mmproj_path.c_str());
            return true;
        }
        if (mmproj_ctx_) {
            mtmd_free(mmproj_ctx_);
            mmproj_ctx_ = nullptr;
        }
        auto mparams = mtmd_context_params_default();
        mparams.use_gpu = (gpu_layers_ != 0);
        mparams.n_threads = 1;
        mmproj_ctx_ = mtmd_init_from_file(mmproj_path.c_str(), model_, mparams);
        if (!mmproj_ctx_) {
            LOG_ERROR("Failed to load mmproj: %s", mmproj_path.c_str());
            return false;
        }
        mmproj_path_ = mmproj_path;
        LOG_INFO("mmproj loaded: %s", mmproj_path.c_str());
        return true;
    }

    std::string infer(const std::string& prompt, int max_tokens) override {
        std::string result;
        infer_stream(prompt, [&](const std::string& piece) { result += piece; }, max_tokens);
        return result;
    }

    void infer_stream(const std::string& prompt,
                      std::function<void(const std::string&)> on_token,
                      int max_tokens,
                      double temperature = 0.7,
                      double top_p = 0.9,
                      double repeat_penalty = 1.1) override {
        if (!loaded_ || !ctx_) {
            on_token("[error] model not loaded");
            return;
        }

        auto* vocab = llama_model_get_vocab(model_);
        int ctx_size = static_cast<int>(llama_n_ctx(ctx_));
        int n_batch = static_cast<int>(llama_n_batch(ctx_));

        int n_tokens = llama_tokenize(vocab, prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            tokens_.data(), static_cast<int32_t>(tokens_.size()),
            true, false);
        if (n_tokens <= 0) {
            on_token("[error] tokenization failed");
            return;
        }

        LOG_DEBUG("Prompt tokenized: %d tokens (batch=%d, ctx=%d)", n_tokens, n_batch, ctx_size);

        std::random_device rd;
        auto* smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(static_cast<float>(top_p), 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_penalties(-1, static_cast<float>(repeat_penalty), 0.0f, 0.0f));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(static_cast<float>(temperature)));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(rd()));

        // Process prompt in chunks if it exceeds batch size
        int pos = 0;
        while (pos < n_tokens) {
            int chunk = std::min(n_tokens - pos, n_batch);
            auto batch = llama_batch_get_one(tokens_.data() + pos, chunk);
            if (llama_decode(ctx_, batch) != 0) {
                LOG_ERROR("llama_decode failed at pos=%d, chunk=%d", pos, chunk);
                break;
            }
            pos += chunk;
        }

        n_ctx_pos_ += n_tokens;

        // Generate tokens
        for (int i = 0; i < max_tokens; ++i) {
            llama_token id = llama_sampler_sample(smpl, ctx_, -1);
            if (id == llama_vocab_eos(vocab)) break;

            char piece[32];
            int len = llama_token_to_piece(vocab, id, piece, sizeof(piece), 0, false);
            if (len > 0) {
                on_token(std::string(piece, len));
            }

            tokens_[0] = id;
            auto batch = llama_batch_get_one(tokens_.data(), 1);
            if (llama_decode(ctx_, batch) != 0) break;
            ++n_ctx_pos_;
        }

        llama_sampler_free(smpl);
    }

    std::vector<float> embed(const std::string& text) override {
        if (!loaded_ || !ctx_ || !model_) return {};

        auto* vocab = llama_model_get_vocab(model_);
        int n_tokens = llama_tokenize(vocab, text.c_str(),
            static_cast<int32_t>(text.size()),
            tokens_.data(), static_cast<int32_t>(tokens_.size()),
            true, false);
        if (n_tokens <= 0) return {};

        // Clamp to context
        if (n_tokens > static_cast<int>(llama_n_ctx(ctx_))) {
            n_tokens = static_cast<int>(llama_n_ctx(ctx_));
        }

        auto batch = llama_batch_get_one(tokens_.data(), n_tokens);
        int ret = llama_decode(ctx_, batch);
        if (ret != 0) return {};

        // Get embeddings from the last token
        const float* emb = llama_get_embeddings(ctx_);
        if (!emb) {
            // If the model doesn't natively support embeddings,
            // use logits from the last token as a crude embedding
            const float* logits = llama_get_logits_ith(ctx_, n_tokens - 1);
            if (!logits) return {};
            int n_vocab = llama_vocab_n_tokens(vocab);
            int dim = std::min(n_vocab, 512); // limit dimension
            return std::vector<float>(logits, logits + dim);
        }

        int n_embd = llama_model_n_embd(model_);
        return std::vector<float>(emb, emb + n_embd);
    }

    float evaluate(const std::string& prompt) override {
        if (!loaded_ || !ctx_) return 0.0f;
        auto* vocab = llama_model_get_vocab(model_);

        int n_tokens = llama_tokenize(vocab, prompt.c_str(),
            static_cast<int32_t>(prompt.size()),
            tokens_.data(), static_cast<int32_t>(tokens_.size()),
            true, false);
        if (n_tokens <= 0) return -1.0f;

        auto batch = llama_batch_get_one(tokens_.data(), n_tokens);
        int64_t t0 = llama_time_us();
        int ret = llama_decode(ctx_, batch);
        int64_t t1 = llama_time_us();

        return ret == 0 ? static_cast<float>(t1 - t0) / 1000.0f : -1.0f;
    }

    PerplexityResult perplexity(const std::string& text) override {
        PerplexityResult result;
        if (!loaded_ || !ctx_ || !model_) {
            result.error_msg = "Model not loaded";
            return result;
        }

        auto* vocab = llama_model_get_vocab(model_);
        int n_vocab = llama_vocab_n_tokens(vocab);
        int ctx_size = static_cast<int>(llama_n_ctx(ctx_));

        // Tokenize
        std::vector<llama_token> all_tokens(ctx_size * 4);
        int n_tokens = llama_tokenize(vocab, text.data(),
            static_cast<int32_t>(text.size()),
            all_tokens.data(), static_cast<int32_t>(all_tokens.size()),
            true, false);
        if (n_tokens <= 0) {
            result.error_msg = "Tokenization failed or empty dataset";
            return result;
        }
        all_tokens.resize(n_tokens);

        if (n_tokens < 10) {
            result.error_msg = "Dataset too small (< 10 tokens)";
            return result;
        }

        result.total_tokens = n_tokens;

        // Allocate batch for up to ctx_size tokens
        llama_batch batch = llama_batch_init(ctx_size, 0, 1);

        double nll_sum = 0.0;
        int64_t count = 0;
        int stride = ctx_size / 2; // 50% overlap

        for (int i = 0; i < n_tokens - 1; i += stride) {
            int n_batch = std::min(ctx_size, n_tokens - i);

            // Fill batch
            batch.n_tokens = n_batch;
            for (int j = 0; j < n_batch; j++) {
                batch.token[j]  = all_tokens[i + j];
                batch.pos[j]    = j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = (j < n_batch - 1) ? 1 : 0;
            }

            int ret = llama_decode(ctx_, batch);
            if (ret != 0) {
                // KV cache full — clear and retry
                llama_memory_clear(llama_get_memory(ctx_), true);
                // Retry with smaller batch
                n_batch = std::min(ctx_size / 2, n_tokens - i);
                batch.n_tokens = n_batch;
                for (int j = 0; j < n_batch; j++) {
                    batch.token[j]  = all_tokens[i + j];
                    batch.pos[j]    = j;
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j] = (j < n_batch - 1) ? 1 : 0;
                }
                ret = llama_decode(ctx_, batch);
                if (ret != 0) continue; // skip this chunk
            }

            int n_logits = n_batch - 1;
            for (int j = 0; j < n_logits; j++) {
                float* logits = llama_get_logits_ith(ctx_, j);
                if (!logits) continue;

                llama_token correct = all_tokens[i + j + 1];
                if (correct < 0 || correct >= n_vocab) continue;

                // Stable softmax: subtract max to avoid overflow
                float max_val = -INFINITY;
                for (int k = 0; k < n_vocab; k++) {
                    if (logits[k] > max_val) max_val = logits[k];
                }

                double sum_exp = 0.0;
                for (int k = 0; k < n_vocab; k++) {
                    sum_exp += exp(static_cast<double>(logits[k]) - max_val);
                }

                double prob = exp(static_cast<double>(logits[correct]) - max_val) / sum_exp;
                nll_sum += -log(prob);
                count++;
            }

            // Clear KV cache for next window
            llama_memory_clear(llama_get_memory(ctx_), true);
        }

        llama_batch_free(batch);

        if (count == 0) {
            result.error_msg = "No tokens processed";
            return result;
        }

        result.processed_tokens = count;
        result.cross_entropy = nll_sum / count;
        result.perplexity = exp(nll_sum / count);
        result.valid = true;
        return result;
    }

    ModelMetrics metrics() const override {
        ModelMetrics m;
        if (model_) {
            llama_model_desc(model_, desc_buf_, sizeof(desc_buf_));
            m.model_name = desc_buf_;
            m.parameter_count = llama_model_n_params(model_);
            m.model_size_bytes = llama_model_size(model_);
            m.layer_count = llama_model_n_layer(model_);
            m.inference_memory_peak = m.model_size_bytes;
        }
        return m;
    }

    std::string architecture() const override {
        if (!model_) return "";
        llama_model_desc(model_, desc_buf_, sizeof(desc_buf_));
        return desc_buf_;
    }

    size_t vocab_size() const override {
        if (!model_) return 0;
        auto* vocab = llama_model_get_vocab(model_);
        return llama_vocab_n_tokens(vocab);
    }

    size_t context_length() const override {
        return ctx_ ? llama_n_ctx(ctx_) : 0;
    }

    MemoryBytes memory_usage() const override {
        return model_ ? llama_model_size(model_) : 0;
    }

    bool offload_layers(size_t n) override {
        if (!loaded_) return false;
        if (model_path_.empty()) return false;

        int new_gpu;
        if (n == 0) {
            // 0 = auto: use all layers (Metal auto-detect)
            new_gpu = -1;
        } else {
            new_gpu = static_cast<int>(n);
        }

        if (new_gpu == gpu_layers_) {
            LOG_DEBUG("offload_layers(%zu): no change needed", n);
            return true;
        }

        LOG_INFO("Reloading model with gpu_layers=%d (was %d)", new_gpu, gpu_layers_);
        gpu_layers_ = new_gpu;
        return load(model_path_, gpu_layers_, n_ctx_);
    }

private:
    llama_model* model_{nullptr};
    llama_context* ctx_{nullptr};
    mtmd_context* mmproj_ctx_{nullptr};
    bool loaded_{false};
    std::string model_path_;
    std::string mmproj_path_;
    int n_ctx_pos_{0};
    uint32_t n_ctx_{4096};
    int gpu_layers_{-1};
    std::vector<llama_token> tokens_{std::vector<llama_token>(4096)};
    mutable char desc_buf_[256]{};
};

std::unique_ptr<ModelBackend> create_llama_backend() {
    return std::make_unique<LlamaBackend>();
}

} // namespace oraculo
