#pragma once

#include <string>
#include <functional>
#include <unordered_map>
#include <vector>
#include "core/Types.hpp"
#include "core/ModelBackend.hpp"
#include "core/ModelHub.hpp"
#include "core/MetricsCollector.hpp"
#include "core/MemoryStore.hpp"
#include "memory/MemoryManager.hpp"

namespace oraculo {

struct HttpRequest {
    std::string method;
    std::string path;
    std::string body;
    std::unordered_map<std::string, std::string> headers;
};

struct HttpResponse {
    int status_code{200};
    std::string content_type{"application/json"};
    std::string body;
    std::unordered_map<std::string, std::string> extra_headers;
    bool streamed{false}; // true = handler wrote directly to socket
};

struct ChatRequest {
    std::string model;
    std::vector<ChatMessage> messages;
    std::string tools_json;     // serialized tools array, empty if none
    std::string tool_choice;    // "auto", "none", "required", or function name
    std::string conversation_id;
    int max_tokens{256};
    double temperature{0.7};
    double top_p{0.9};
    bool stream{false};
};

struct ToolCall {
    std::string id;
    std::string type{"function"};
    std::string name;
    std::string arguments; // JSON string
};

struct ChatResponse {
    std::string id;
    std::string model;
    std::string content;
    std::vector<ToolCall> tool_calls;
    std::string conversation_id;
    std::string finish_reason{"stop"};
    int prompt_tokens{0};
    int completion_tokens{0};
};

struct ModelSpec {
    std::string name;
    std::string path;
    std::string mmproj_path; // optional multimodal projector
    uint32_t ctx_size{4096}; // context window size
};

class ServeHandler {
public:
    ServeHandler(int port = 8080, bool agent_mode = false);
    ~ServeHandler();

    void setAgentMode(bool v) { agent_mode_ = v; }
    bool agentMode() const { return agent_mode_; }

    void setMemoryStore(std::shared_ptr<MemoryStore> memory) { memory_ = std::move(memory); }
    MemoryStore* memoryStore() const { return memory_.get(); }

    void setApiKey(const std::string& key) { api_key_ = key; }
    const std::string& apiKey() const { return api_key_; }

    bool start();
    void stop();
    bool isRunning() const { return running_; }

    // Add a model to serve (can be called multiple times)
    void addModel(const std::string& name, const std::string& path,
                  const std::string& mmproj_path = "",
                  uint32_t ctx_size = 4096);

    // Convenience: single model from path (name derived from filename)
    void setModelPath(const std::string& path);

private:
    int port_;
    int server_fd_{-1};
    bool running_{false};
    bool agent_mode_{false};
    std::string api_key_;
    std::vector<ModelSpec> model_specs_;
    std::unordered_map<std::string, std::unique_ptr<ModelBackend>> backends_;
    std::shared_ptr<MemoryStore> memory_;
    std::unordered_map<std::string, std::vector<ChatMessage>> conversations_;
    MemoryManager mem_mgr_;

    // Look up a backend by model name
    ModelBackend* findModel(const std::string& name) const;
    static std::string modelNameFromPath(const std::string& path);

    // Socket helpers
    bool setupSocket();
    void acceptLoop();
    void handleClient(int client_fd);

    // HTTP parsing
    HttpRequest parseRequest(const std::string& raw);
    HttpResponse handleRequest(const HttpRequest& req, int client_fd);

    // API handlers
    HttpResponse handleChatCompletions(const HttpRequest& req, int client_fd);
    HttpResponse handleModels(const HttpRequest& req);
    HttpResponse handleHealth();
    HttpResponse handleMetrics();

    // SSE streaming helpers
    void sendSseHeaders(int client_fd, int status_code = 200);
    void sendSseEvent(int client_fd, const std::string& event_data);
    void sendSseDone(int client_fd);

    // Inference with resource check
    ChatResponse runInference(const ChatRequest& req);

    // OpenAI JSON formatting
    std::string formatChatResponse(const ChatResponse& resp);
    std::string formatModelsResponse();

    // Request ID generation
    static std::string generateId();

public:
    MetricsCollector metrics;
};

// Free function: parse tool calls from model output
std::vector<ToolCall> parseToolCalls(const std::string& content,
                                     const std::string& id_prefix);

} // namespace oraculo
