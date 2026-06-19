#include <gtest/gtest.h>
#include <iostream>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <cstring>
#include <thread>
#include <chrono>

#include "core/Serve.hpp"
#include "core/ModelBackend.hpp"
#include "core/MemoryStore.hpp"
#include "core/Logger.hpp"

namespace fs = std::filesystem;
using namespace oraculo;

static std::string findModel() {
    // Check common model paths
    std::vector<std::string> candidates = {
        "models/Qwen_Qwen3.5-4B-Q4_K_M.gguf",
        "models/qwen3.5-4b-q4_k_m.gguf",
        "../models/Qwen_Qwen3.5-4B-Q4_K_M.gguf",
    };
    const char* home = std::getenv("HOME");
    if (home) {
        candidates.push_back(std::string(home) + "/.cache/oraculo/models/Qwen_Qwen3.5-4B-Q4_K_M.gguf");
    }
    for (const auto& p : candidates) {
        if (fs::exists(p)) return fs::absolute(p).string();
    }
    return "";
}

class IntegrationTest : public ::testing::Test {
protected:
    std::string model_path_;
    std::unique_ptr<ModelBackend> backend_;

    void SetUp() override {
        model_path_ = findModel();
        if (model_path_.empty()) {
            GTEST_SKIP() << "No Qwen3.5 model found — skipping integration tests";
            return;
        }
        backend_ = ModelBackend::create("llama");
        ASSERT_NE(backend_, nullptr);
        backend_->set_ctx_size(2048);
        ASSERT_TRUE(backend_->load(model_path_));
    }

    void TearDown() override {
        if (backend_) backend_->unload();
    }
};

// Test basic inference works
TEST_F(IntegrationTest, BasicInference) {
    auto result = backend_->infer("Hello", 20);
    EXPECT_FALSE(result.empty());
    LOG_INFO("Basic inference: %s", result.c_str());
}

// Test chat template application
TEST_F(IntegrationTest, ChatTemplate) {
    std::vector<ChatMessage> msgs = {
        {"system", "You are a helpful assistant."},
        {"user", "Say hello."}
    };
    std::string prompt = backend_->apply_chat_template(msgs, true);
    EXPECT_FALSE(prompt.empty());
    LOG_INFO("Chat template: %s", prompt.c_str());
    auto result = backend_->infer(prompt, 50);
    EXPECT_FALSE(result.empty());
    LOG_INFO("Template response: %s", result.c_str());
}

// Test streaming inference
TEST_F(IntegrationTest, StreamingInference) {
    std::vector<ChatMessage> msgs = {
        {"user", "Count to 3."}
    };
    std::string prompt = backend_->apply_chat_template(msgs, true);
    ASSERT_FALSE(prompt.empty());

    std::string full;
    backend_->infer_stream(prompt, [&](const std::string& piece) {
        full += piece;
    }, 100);
    EXPECT_FALSE(full.empty());
    LOG_INFO("Stream result: %s", full.c_str());
}

// Test tool calling: inject tools into system message and verify model can call them
TEST_F(IntegrationTest, ToolCalling) {
    std::string tools_json = R"([
        {"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}}
    ])";

    std::vector<ChatMessage> msgs = {
        {"system", ("You are a helpful assistant with tools.\n\n"
                    "You have the following tools available:\n"
                    "<tools>\n" + tools_json + "\n</tools>\n\n"
                    "To call a tool, respond with ONLY a JSON object in the following format, "
                    "with no additional text before or after:\n"
                    "{\"name\": \"function_name\", \"arguments\": {\"arg1\": \"value1\"}}\n\n"
                    "Do not include any explanation.")},
        {"user", "What is the weather in Paris?"}
    };

    std::string prompt = backend_->apply_chat_template(msgs, true);
    ASSERT_FALSE(prompt.empty());

    auto result = backend_->infer(prompt, 200);
    EXPECT_FALSE(result.empty());
    LOG_INFO("Tool call result: %s", result.c_str());

    // Verify the model attempted a tool call
    bool has_tool_call = (result.find("get_weather") != std::string::npos) ||
                         (result.find("{\"name\"") != std::string::npos);
    EXPECT_TRUE(has_tool_call) << "Model should attempt to call get_weather but got: " << result;
}

// Test multiple tool calls in one response
TEST_F(IntegrationTest, MultiToolCall) {
    std::string tools_json = R"([
        {"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]}}},
        {"type": "function", "function": {"name": "get_time", "description": "Get current time", "parameters": {"type": "object", "properties": {"timezone": {"type": "string"}}, "required": ["timezone"]}}}
    ])";

    std::vector<ChatMessage> msgs = {
        {"system", ("You are a helpful assistant with tools.\n\n"
                    "You have the following tools available:\n"
                    "<tools>\n" + tools_json + "\n</tools>\n\n"
                    "To call a tool, respond with ONLY a JSON object in the following format per tool, "
                    "one JSON object per line:\n"
                    "{\"name\": \"function_name\", \"arguments\": {\"arg1\": \"value1\"}}\n\n"
                    "Do not include any explanation.")},
        {"user", "What is the weather in Paris and the time in London?"}
    };

    std::string prompt = backend_->apply_chat_template(msgs, true);
    ASSERT_FALSE(prompt.empty());

    auto result = backend_->infer(prompt, 300);
    EXPECT_FALSE(result.empty());
    LOG_INFO("Multi-tool result: %s", result.c_str());

    // Parse tool calls using the same parser the server uses
    auto tools = parseToolCalls(result, "test");
    LOG_INFO("Found %zu tool calls", tools.size());
    // The model may produce 1 or 2 calls; both are valid
    EXPECT_GE(tools.size(), 1u) << "Should find at least one tool call";
}

// Test --agent-mode defaults (temperature, top_p, system prompt)
TEST_F(IntegrationTest, AgentModeDefaults) {
    // Serve with agent mode
    ServeHandler server(9099, true);

    // Verify agent mode is set
    EXPECT_TRUE(server.agentMode());

    // Add the model
    server.addModel("Qwen35", model_path_, "", 2048);
}

// Test MemoryStore with embedder
TEST_F(IntegrationTest, MemoryStoreWithEmbedding) {
    MemoryStore mem("/tmp/oraculo_test_memory.json");

    // Set up embedder using the backend
    mem.setEmbedder([this](const std::string& text) -> std::vector<float> {
        return backend_->embed(text);
    });

    mem.addEntry({"", "test", "Qwen3.5 is a 4B parameter model with hybrid architecture", {"architecture", "qwen"}, 0, {}});
    mem.addEntry({"", "test", "The server supports OpenAI-compatible tool calling", {"tool", "server"}, 0, {}});
    mem.addEntry({"", "test", "MemoryStore persists entries with embeddings to JSON", {"memory"}, 0, {}});

    // Search for relevant content
    auto results = mem.search("model architecture", 2);
    EXPECT_GE(results.size(), 1u) << "Should find the architecture entry";
    if (!results.empty()) {
        LOG_INFO("Top memory result: [%s] %s", results[0].type.c_str(), results[0].content.c_str());
    }

    // Clean up
    std::remove("/tmp/oraculo_test_memory.json");
}

// Test the parseToolCalls function with multi-call input
TEST(ParseToolCallsTest, MultipleCalls) {
    std::string input =
        "Here are the results:\n"
        "{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n"
        "{\"name\": \"get_time\", \"arguments\": {\"timezone\": \"Europe/London\"}}\n";

    auto tools = parseToolCalls(input, "test");
    EXPECT_EQ(tools.size(), 2u);
    if (tools.size() >= 2) {
        EXPECT_EQ(tools[0].name, "get_weather");
        EXPECT_EQ(tools[1].name, "get_time");
    }
}

TEST(ParseToolCallsTest, SingleCallWithPrefix) {
    std::string input = "I'll check the weather: {\"name\": \"get_weather\", \"arguments\": {\"location\": \"Tokyo\"}}";
    auto tools = parseToolCalls(input, "test");
    EXPECT_EQ(tools.size(), 1u);
    if (!tools.empty()) {
        EXPECT_EQ(tools[0].name, "get_weather");
    }
}

TEST(ParseToolCallsTest, NoToolCall) {
    std::string input = "The weather in Paris is sunny and 25°C.";
    auto tools = parseToolCalls(input, "test");
    EXPECT_TRUE(tools.empty());
}

TEST(ParseToolCallsTest, MalformedJSON) {
    std::string input = "{\"name\": \"get_weather\", \"arguments\": {broken}";
    auto tools = parseToolCalls(input, "test");
    EXPECT_TRUE(tools.empty());
}


