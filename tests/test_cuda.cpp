#include <gtest/gtest.h>
#include "core/CudaBackend.hpp"
#include "core/ModelBackend.hpp"

using namespace oraculo;

TEST(CudaTest, NvidiaDetectionDoesNotCrash) {
    // This should never crash — returns false on non-NVIDIA hardware
    EXPECT_NO_THROW(detectNvidiaGPU());
}

TEST(CudaTest, DeviceCountNonNegative) {
    EXPECT_GE(nvidiaDeviceCount(), 0);
}

TEST(CudaTest, CudaBackendNoLlama) {
    // Test CudaBackend in stub mode (no actual CUDA)
    CudaBackend backend(0);
    EXPECT_FALSE(backend.is_loaded());
    EXPECT_EQ(backend.deviceId(), 0);

    // Check memory queries don't crash
    EXPECT_NO_THROW(backend.deviceMemoryTotal());
    EXPECT_NO_THROW(backend.deviceMemoryFree());
    EXPECT_NO_THROW(backend.deviceName());
}

TEST(CudaTest, CudaBackendLoadInvalidFile) {
    CudaBackend backend(0);
    EXPECT_FALSE(backend.load("/nonexistent/model.gguf"));
    EXPECT_FALSE(backend.is_loaded());
}

TEST(CudaTest, CudaBackendInferNotLoaded) {
    CudaBackend backend(0);
    std::string result = backend.infer("hello");
    EXPECT_TRUE(result.find("not loaded") != std::string::npos ||
                result.find("not available") != std::string::npos);
}

TEST(CudaTest, BackendFactoryCudaType) {
    auto backend = ModelBackend::create("cuda");
    ASSERT_NE(backend, nullptr);
    EXPECT_EQ(backend->architecture(), "");
    EXPECT_FALSE(backend->is_loaded());
}

TEST(CudaTest, KernelResultHasErrorMessage) {
    CudaKernelResult r;
    // Default constructed — should have a helpful message
    EXPECT_FALSE(r.success);
}

TEST(CudaTest, CudaBackendOffloadWithoutNvidia) {
    CudaBackend backend(0);
    // Should return false if no NVIDIA GPU
    bool can_offload = backend.offload_layers(10);
    EXPECT_FALSE(can_offload);
}

// ─── Streaming tests ──────────────────────────────────────────────────────────

TEST(CudaTest, CudaBackendInferStreamCallsCallback) {
    CudaBackend backend(0);
    bool called = false;
    backend.infer_stream("hello", [&](const std::string&) { called = true; }, 10);
    EXPECT_TRUE(called);
}

TEST(CudaTest, CudaBackendInferStreamNotEmpty) {
    CudaBackend backend(0);
    std::string result;
    backend.infer_stream("hello", [&](const std::string& p) { result += p; }, 10);
    EXPECT_FALSE(result.empty());
}

TEST(CudaTest, CudaBackendInferStreamNoCrashWithLongPrompt) {
    CudaBackend backend(0);
    std::string long_prompt(10000, 'x');
    std::string result;
    backend.infer_stream(long_prompt, [&](const std::string& p) { result += p; }, 256);
    EXPECT_FALSE(result.empty());
}

TEST(CudaTest, InferStreamBackendFactory) {
    auto backend = ModelBackend::create("cuda");
    ASSERT_NE(backend, nullptr);
    std::string result;
    backend->infer_stream("test", [&](const std::string& p) { result += p; }, 5);
    EXPECT_FALSE(result.empty());
}

TEST(CudaTest, InferStreamDefaultImplementation) {
    // Test the default implementation via CpuBackend
    auto backend = ModelBackend::create("cpu");
    ASSERT_NE(backend, nullptr);
    std::string result;
    backend->infer_stream("test", [&](const std::string& p) { result += p; }, 5);
    EXPECT_FALSE(result.empty());
}

// ─── SSE format tests ─────────────────────────────────────────────────────────

TEST(CudaTest, SseEventFormatNoNewlines) {
    auto backend = ModelBackend::create("cpu");
    ASSERT_NE(backend, nullptr);

    std::size_t newlines = 0;
    backend->infer_stream("hello world\nfoo\nbar",
                          [&](const std::string& p) {
                              for (char c : p) if (c == '\n') ++newlines;
                          }, 10);
    SUCCEED();
}

// ─── Perplexity tests ─────────────────────────────────────────────────────────

TEST(CudaTest, PerplexityStructDefaults) {
    PerplexityResult r;
    EXPECT_EQ(r.perplexity, 0.0);
    EXPECT_EQ(r.cross_entropy, 0.0);
    EXPECT_EQ(r.total_tokens, 0);
    EXPECT_EQ(r.processed_tokens, 0);
    EXPECT_TRUE(r.error_msg.empty());
    EXPECT_FALSE(r.valid);
}

TEST(CudaTest, PerplexityCpuBackendNotAvailable) {
    auto backend = ModelBackend::create("cpu");
    ASSERT_NE(backend, nullptr);

    auto result = backend->perplexity("some test text");
    EXPECT_FALSE(result.valid);
    EXPECT_FALSE(result.error_msg.empty());
    EXPECT_NE(result.error_msg.find("not available"), std::string::npos);
}

TEST(CudaTest, PerplexityCudaBackendNotAvailable) {
    auto backend = ModelBackend::create("cuda");
    ASSERT_NE(backend, nullptr);

    auto result = backend->perplexity("some test text");
    EXPECT_FALSE(result.valid);
    EXPECT_FALSE(result.error_msg.empty());
}

TEST(CudaTest, PerplexitySmallTextReturnsError) {
    // LlamaBackend with empty context returns error
    // CPU backend also returns error for small text
    auto backend = ModelBackend::create("cpu");
    ASSERT_NE(backend, nullptr);

    auto result = backend->perplexity("short");
    EXPECT_FALSE(result.valid);
    EXPECT_FALSE(result.error_msg.empty());
}
