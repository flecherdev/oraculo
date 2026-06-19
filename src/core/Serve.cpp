#include "core/Serve.hpp"
#include "core/ChatHtml.hpp"
#include "core/Logger.hpp"
#include "core/Json.hpp"
#include "core/ModelBackend.hpp"

#include <cstring>
#include <sstream>
#include <thread>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <filesystem>
namespace fs = std::filesystem;

// Socket headers (POSIX)
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <fcntl.h>
#include <poll.h>

namespace oraculo {

// Tool call parser declaration (definition after ServeHandler methods)
std::vector<ToolCall> parseToolCalls(const std::string& content,
                                     const std::string& id_prefix);

// ─── Constructor / Destructor ───────────────────────────────────────────────

ServeHandler::ServeHandler(int port, bool agent_mode)
    : port_(port), agent_mode_(agent_mode) {}

ServeHandler::~ServeHandler() {
    stop();
}

// ─── Public API ──────────────────────────────────────────────────────────────

void ServeHandler::addModel(const std::string& name, const std::string& path,
                            const std::string& mmproj_path,
                            uint32_t ctx_size) {
    model_specs_.push_back({name, path, mmproj_path, ctx_size});
}

void ServeHandler::setModelPath(const std::string& path) {
    model_specs_.clear();
    model_specs_.push_back({modelNameFromPath(path), path});
}

std::string ServeHandler::modelNameFromPath(const std::string& path) {
    std::string stem = fs::path(path).stem().string();
    // GGUF files with multiple extensions like .Q2_K.gguf:
    // stem returns "tinyllama-1.1b.Q2_K" for "tinyllama-1.1b.Q2_K.gguf"
    return stem;
}

bool ServeHandler::start() {
    if (!setupSocket()) return false;

    running_ = true;

    // Load all specified models
    for (const auto& spec : model_specs_) {
        auto backend = ModelBackend::create("llama");
        if (!backend) {
            LOG_WARN("llama.cpp backend not available, using CPU fallback");
            backend = ModelBackend::create("cpu");
        }
        if (backend) {
            backend->set_ctx_size(spec.ctx_size);
            if (!backend->load(spec.path)) {
                LOG_ERROR("Failed to load model '%s': %s", spec.name.c_str(), spec.path.c_str());
                continue;
            }
        }
        if (backend && backend->is_loaded()) {
            LOG_INFO("Model loaded: %s (%s)", spec.name.c_str(), spec.path.c_str());
            // Load mmproj if specified
            if (!spec.mmproj_path.empty()) {
                if (backend->load_mmproj(spec.mmproj_path)) {
                    LOG_INFO("mmproj loaded for '%s': %s", spec.name.c_str(), spec.mmproj_path.c_str());
                } else {
                    LOG_WARN("mmproj not supported or failed for '%s': %s",
                             spec.name.c_str(), spec.mmproj_path.c_str());
                }
            }
            backends_[spec.name] = std::move(backend);
        }
    }

    metrics.poll();
    metrics.setLoadedModels(static_cast<int>(backends_.size()));

    LOG_INFO("Server listening on port %d (%zu model(s) loaded)", port_, backends_.size());
    acceptLoop();
    return true;
}

void ServeHandler::stop() {
    running_ = false;
    if (server_fd_ >= 0) {
        ::close(server_fd_);
        server_fd_ = -1;
    }
    for (auto& [name, backend] : backends_) {
        (void)name;
        backend->unload();
    }
    backends_.clear();
    model_specs_.clear();
}

// ─── Socket Setup ───────────────────────────────────────────────────────────

bool ServeHandler::setupSocket() {
    server_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (server_fd_ < 0) {
        LOG_ERROR("Failed to create socket");
        return false;
    }

    int opt = 1;
    if (::setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt)) < 0) {
        LOG_ERROR("Failed to set SO_REUSEADDR");
        ::close(server_fd_);
        return false;
    }

    // Enable keepalive on server socket
    if (::setsockopt(server_fd_, SOL_SOCKET, SO_KEEPALIVE, &opt, sizeof(opt)) < 0) {
        LOG_WARN("Failed to set SO_KEEPALIVE");
    }

#if defined(TCP_KEEPIDLE)
    // macOS: TCP_KEEPALIVE, Linux: TCP_KEEPIDLE
    int idle_sec = 60;
    if (::setsockopt(server_fd_, IPPROTO_TCP, TCP_KEEPIDLE, &idle_sec, sizeof(idle_sec)) < 0) {
        // macOS uses TCP_KEEPALIVE instead
        #if defined(TCP_KEEPALIVE)
        ::setsockopt(server_fd_, IPPROTO_TCP, TCP_KEEPALIVE, &idle_sec, sizeof(idle_sec));
        #endif
    }
    int interval_sec = 10;
    ::setsockopt(server_fd_, IPPROTO_TCP, TCP_KEEPINTVL, &interval_sec, sizeof(interval_sec));
    int max_probes = 3;
    ::setsockopt(server_fd_, IPPROTO_TCP, TCP_KEEPCNT, &max_probes, sizeof(max_probes));
#endif

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(static_cast<uint16_t>(port_));

    if (::bind(server_fd_, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        LOG_ERROR("Failed to bind to port %d", port_);
        ::close(server_fd_);
        return false;
    }

    if (::listen(server_fd_, 5) < 0) {
        LOG_ERROR("Failed to listen on port %d", port_);
        ::close(server_fd_);
        return false;
    }

    LOG_INFO("Server socket ready on port %d (keepalive enabled)", port_);
    return true;
}

void ServeHandler::acceptLoop() {
    while (running_) {
        // Use poll() with 1-second timeout so we can check running_ periodically
        struct pollfd pfd;
        pfd.fd = server_fd_;
        pfd.events = POLLIN;
        int ret = ::poll(&pfd, 1, 1000);
        if (ret < 0) {
            if (running_) LOG_ERROR("poll failed");
            break;
        }
        if (ret == 0) continue; // timeout, loop to check running_

        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        int client_fd = ::accept(server_fd_, (struct sockaddr*)&client_addr, &client_len);

        if (client_fd < 0) {
            if (running_) {
                LOG_ERROR("Accept failed");
            }
            break;
        }

        // Set receive timeout on client socket (30 seconds)
        struct timeval tv;
        tv.tv_sec = 30;
        tv.tv_usec = 0;
        ::setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        ::setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

        // Enable keepalive on client socket
        int opt = 1;
        ::setsockopt(client_fd, SOL_SOCKET, SO_KEEPALIVE, &opt, sizeof(opt));

        handleClient(client_fd);
        ::close(client_fd);
    }
}

// ─── HTTP Handling ──────────────────────────────────────────────────────────

void ServeHandler::handleClient(int client_fd) {
    // Read request with timeout
    std::string raw;
    char buf[32768];
    int n;
    while ((n = static_cast<int>(::read(client_fd, buf, sizeof(buf) - 1))) > 0) {
        buf[n] = '\0';
        raw += buf;
        // Check for end of headers (support both \r\n\r\n and \n\n)
        auto sep = raw.find("\r\n\r\n");
        if (sep == std::string::npos) sep = raw.find("\n\n");
        if (sep != std::string::npos) {
            // Parse Content-Length from headers to read the full body
            auto cl_pos = raw.find("Content-Length:");
            if (cl_pos == std::string::npos) cl_pos = raw.find("content-length:");
            if (cl_pos != std::string::npos) {
                cl_pos += 15; // skip past "Content-Length:"
                while (cl_pos < raw.size() && raw[cl_pos] == ' ') ++cl_pos;
                auto cl_end = cl_pos;
                while (cl_end < raw.size() && raw[cl_end] >= '0' && raw[cl_end] <= '9') ++cl_end;
                int body_len = std::atoi(raw.substr(cl_pos, cl_end - cl_pos).c_str());
                int sep_len = (raw[sep] == '\r') ? 4 : 2;
                int header_end = sep + sep_len;
                int total_needed = header_end + body_len;
                if (static_cast<int>(raw.size()) >= total_needed) break;
            } else {
                break; // no content-length, assume we have everything
            }
        }
    }

    if (raw.empty()) {
        if (n < 0) LOG_WARN("Client read error (timeout or disconnect)");
        return;
    }

    // Check for Connection: keep-alive to support multiple requests
    bool keep_alive = false;
    {
        auto ka_pos = raw.find("Connection:");
        if (ka_pos == std::string::npos) ka_pos = raw.find("connection:");
        if (ka_pos != std::string::npos) {
            ka_pos += 11; // skip past "Connection:"
            while (ka_pos < raw.size() && (raw[ka_pos] == ' ' || raw[ka_pos] == '\t')) ++ka_pos;
            keep_alive = (raw.compare(ka_pos, 10, "keep-alive") == 0 ||
                          raw.compare(ka_pos, 10, "Keep-Alive") == 0);
        }
    }

    auto req = parseRequest(raw);
    auto resp = handleRequest(req, client_fd);

    // If handler already wrote directly to socket (streaming), skip
    if (resp.streamed) return;

    // Build HTTP response
    std::ostringstream response;
    response << "HTTP/1.1 " << resp.status_code << " "
             << (resp.status_code == 200 ? "OK" :
                 resp.status_code == 404 ? "Not Found" :
                 resp.status_code == 400 ? "Bad Request" :
                 resp.status_code == 500 ? "Internal Server Error" : "OK")
             << "\r\n";
    response << "Content-Type: " << resp.content_type << "\r\n";
    response << "Content-Length: " << resp.body.size() << "\r\n";
    response << "Access-Control-Allow-Origin: *\r\n";
    response << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
    response << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n";
    if (keep_alive) {
        response << "Connection: keep-alive\r\n";
        response << "Keep-Alive: timeout=30, max=10\r\n";
    } else {
        response << "Connection: close\r\n";
    }
    for (const auto& [k, v] : resp.extra_headers) {
        response << k << ": " << v << "\r\n";
    }
    response << "\r\n";
    response << resp.body;

    std::string resp_str = response.str();
    ::write(client_fd, resp_str.data(), resp_str.size());
}

HttpRequest ServeHandler::parseRequest(const std::string& raw) {
    HttpRequest req;

    std::istringstream stream(raw);
    std::string line;

    // Request line
    if (std::getline(stream, line)) {
        // Remove \r
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::istringstream line_stream(line);
        line_stream >> req.method >> req.path;
    }

    // Headers
    while (std::getline(stream, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) break;
        auto colon = line.find(':');
        if (colon != std::string::npos) {
            std::string key = line.substr(0, colon);
            std::string val = line.substr(colon + 2); // skip ": "
            req.headers[key] = val;
        }
    }

    // Body (support both \r\n\r\n and \n\n)
    auto body_start = raw.find("\r\n\r\n");
    size_t sep_len = 4;
    if (body_start == std::string::npos) {
        body_start = raw.find("\n\n");
        sep_len = 2;
    }
    if (body_start != std::string::npos) {
        req.body = raw.substr(body_start + sep_len);
    }

    return req;
}

HttpResponse ServeHandler::handleRequest(const HttpRequest& req, int client_fd) {
    // API key auth check
    if (!api_key_.empty()) {
        auto auth_it = req.headers.find("Authorization");
        bool authorized = false;
        if (auth_it != req.headers.end()) {
            const auto& val = auth_it->second;
            // Support "Bearer <key>" and "Bearer<key>" (no space)
            auto bearer_pos = val.find("Bearer");
            if (bearer_pos != std::string::npos) {
                std::string token = val.substr(bearer_pos + 6);
                // Skip leading spaces
                while (!token.empty() && token[0] == ' ') token.erase(0, 1);
                if (token == api_key_) authorized = true;
            }
        }
        if (!authorized) {
            HttpResponse resp;
            resp.status_code = 401;
            json::Object err;
            err["error"] = json::Value("unauthorized");
            err["message"] = json::Value("Invalid API key. Use Authorization: Bearer <key>");
            resp.body = json::Value(std::move(err)).serialize(2);
            resp.extra_headers["WWW-Authenticate"] = "Bearer";
            return resp;
        }
    }

    // CORS preflight
    if (req.method == "OPTIONS") {
        HttpResponse resp;
        resp.status_code = 204;
        return resp;
    }

    // Chat UI (embedded HTML)
    if (req.method == "GET" && (req.path == "/" || req.path == "/chat.html")) {
        HttpResponse resp;
        resp.content_type = "text/html";
        resp.body = chat_html();
        return resp;
    }

    // Health check
    if (req.method == "GET" && req.path == "/health") {
        metrics.trackRequest();
        return handleHealth();
    }

    // List models
    if (req.method == "GET" && req.path == "/v1/models") {
        metrics.trackRequest();
        return handleModels(req);
    }

    // Chat completions
    if (req.method == "POST" && req.path == "/v1/chat/completions") {
        metrics.trackRequest();
        return handleChatCompletions(req, client_fd);
    }

    // Prometheus metrics
    if (req.method == "GET" && req.path == "/metrics") {
        return handleMetrics();
    }

    // 404
    HttpResponse resp;
    resp.status_code = 404;
    resp.body = R"({"error":"not_found","message":"Endpoint not found"})";
    return resp;
}

// ─── API Handlers ───────────────────────────────────────────────────────────

HttpResponse ServeHandler::handleHealth() {
    HttpResponse resp;
    json::Object obj;
    obj["status"] = json::Value("ok");
    obj["model_loaded"] = json::Value(!backends_.empty());

    json::Array models_list;
    for (const auto& [name, backend] : backends_) {
        if (backend && backend->is_loaded()) {
            json::Object m;
            m["name"] = json::Value(name);
            m["architecture"] = json::Value(backend->architecture());
            auto bm = backend->metrics();
            m["parameter_count"] = json::Value(static_cast<int64_t>(bm.parameter_count));
            models_list.push_back(json::Value(std::move(m)));
        }
    }
    obj["models"] = json::Value(std::move(models_list));
    obj["model_count"] = json::Value(static_cast<int64_t>(backends_.size()));

    resp.body = json::Value(std::move(obj)).serialize(2);
    return resp;
}

ModelBackend* ServeHandler::findModel(const std::string& name) const {
    if (name.empty() || name == "default") {
        // Return the first loaded model as default
        if (!backends_.empty()) {
            return backends_.begin()->second.get();
        }
        return nullptr;
    }
    // Exact match first
    auto it = backends_.find(name);
    if (it != backends_.end()) return it->second.get();
    // Fallback: case-insensitive match
    std::string lower;
    lower.resize(name.size());
    for (size_t i = 0; i < name.size(); ++i) lower[i] = static_cast<char>(std::tolower(name[i]));
    for (auto& [key, backend] : backends_) {
        std::string kl;
        kl.resize(key.size());
        for (size_t i = 0; i < key.size(); ++i) kl[i] = static_cast<char>(std::tolower(key[i]));
        if (kl == lower) return backend.get();
    }
    return nullptr;
}

HttpResponse ServeHandler::handleModels(const HttpRequest&) {
    HttpResponse resp;
    resp.body = formatModelsResponse();
    return resp;
}

HttpResponse ServeHandler::handleChatCompletions(const HttpRequest& req, int client_fd) {
    // Parse request body
    json::Value json;
    try {
        json = json::parse(req.body);
    } catch (const std::exception& e) {
        LOG_WARN("JSON parse error: %s | body=%s", e.what(),
                 req.body.substr(0, 512).c_str());
        HttpResponse resp;
        resp.status_code = 400;
        json::Object err;
        err["error"] = json::Value("invalid_json");
        err["message"] = json::Value("Invalid JSON body: " + std::string(e.what()));
        resp.body = json::Value(std::move(err)).serialize(2);
        return resp;
    }
    if (json.is_null()) {
        LOG_WARN("JSON parse returned null | body=%s", req.body.substr(0, 512).c_str());
        HttpResponse resp;
        resp.status_code = 400;
        json::Object err;
        err["error"] = json::Value("invalid_json");
        err["message"] = json::Value("Invalid JSON body (null)");
        resp.body = json::Value(std::move(err)).serialize(2);
        return resp;
    }

    ChatRequest chat_req;
    chat_req.model = json["model"].is_string() ? json["model"].as_string() : "default";
    chat_req.max_tokens = json["max_tokens"].is_int() ? static_cast<int>(json["max_tokens"].as_int()) : 256;
    chat_req.temperature = json["temperature"].is_float() ? json["temperature"].as_float() : 0.7;
    chat_req.top_p = json["top_p"].is_float() ? json["top_p"].as_float() : 0.9;
    chat_req.stream = json["stream"].is_bool() && json["stream"].as_bool();

    // Extract conversation_id from header or body
    auto conv_hdr = req.headers.find("X-Conversation-Id");
    if (conv_hdr != req.headers.end() && !conv_hdr->second.empty()) {
        chat_req.conversation_id = conv_hdr->second;
    } else {
        chat_req.conversation_id = json["conversation_id"].is_string()
            ? json["conversation_id"].as_string() : "";
    }
    if (chat_req.conversation_id.empty()) {
        chat_req.conversation_id = "conv_" + generateId();
    }

    // Parse messages
    auto msgs = json["messages"];
    if (msgs.is_array()) {
        for (size_t i = 0; i < msgs.size(); ++i) {
            auto m = msgs[i];
            ChatMessage msg;
            msg.role = m["role"].is_string() ? m["role"].as_string() : "user";
            msg.content = m["content"].is_string() ? m["content"].as_string() : "";
            chat_req.messages.push_back(msg);
        }
    }

    // Merge with stored conversation history if this is a continuation
    auto conv_it = conversations_.find(chat_req.conversation_id);
    if (conv_it != conversations_.end() && !conv_it->second.empty()) {
        auto& history = conv_it->second;
        // Only merge if the incoming messages don't start from scratch
        // Check if first incoming message matches first history message
        bool is_new_conversation = false;
        if (!chat_req.messages.empty() && !history.empty()) {
            const auto& first_in = chat_req.messages[0];
            const auto& first_hist = history[0];
            is_new_conversation = (first_in.role != first_hist.role ||
                                   first_in.content != first_hist.content);
        } else {
            is_new_conversation = true;
        }

        if (!is_new_conversation) {
            if (chat_req.messages.size() < history.size()) {
                chat_req.messages = history;
            }
        }
    }

    // Store user messages in conversation history
    {
        auto& history = conversations_[chat_req.conversation_id];
        bool first_entry = history.empty();
        if (first_entry) {
            history = chat_req.messages;
        } else {
            // Append any new user messages not already in history
            // Messages before the last assistant in history are already stored
            if (chat_req.messages.size() > history.size()) {
                for (size_t i = history.size(); i < chat_req.messages.size(); ++i) {
                    history.push_back(chat_req.messages[i]);
                }
            }
        }
    }

    // Parse tools
    auto tools_val = json["tools"];
    if (tools_val.is_array() && tools_val.size() > 0) {
        chat_req.tools_json = tools_val.serialize(0);
        chat_req.tool_choice = json["tool_choice"].is_string() ? json["tool_choice"].as_string() : "auto";
    }

    // Apply agent-mode defaults if enabled
    if (agent_mode_) {
        if (!json["temperature"].is_float()) chat_req.temperature = 0.6;
        if (!json["top_p"].is_float()) chat_req.top_p = 0.95;
        bool has_agent_prompt = false;
        for (const auto& m : chat_req.messages) {
            if (m.role == "system" && m.content.find("agent") != std::string::npos) {
                has_agent_prompt = true;
                break;
            }
        }
        if (!has_agent_prompt) {
            chat_req.messages.insert(chat_req.messages.begin(),
                ChatMessage{"system",
                    "You are an AI coding agent. You have access to tools and can call them "
                    "to accomplish tasks. Think step by step and use tools when appropriate."});
        }
    }

    // Check resources before inference
    auto snap = mem_mgr_.pollResources();
    LOG_INFO("Chat request | model=%s | stream=%d | RAM=%.1f%% used | messages=%zu",
             chat_req.model.c_str(), chat_req.stream, snap.ram_usage_ratio() * 100, chat_req.messages.size());

    // Resolve model backend
    ModelBackend* model_backend = findModel(chat_req.model);
    if (!model_backend && !backends_.empty()) {
        // Model specified but not found
        HttpResponse resp;
        resp.status_code = 404;
        json::Object err;
        err["error"] = json::Value("model_not_found");
        err["message"] = json::Value("Model '" + chat_req.model + "' not available. Available: " + [this]() {
            std::string s;
            for (const auto& [n, _] : backends_) {
                (void)_;
                if (!s.empty()) s += ", ";
                s += n;
            }
            return s;
        }());
        resp.body = json::Value(std::move(err)).serialize(2);
        return resp;
    }

    // Inject tool definitions into messages if present
    std::vector<ChatMessage> tool_messages;
    const auto& msgs_for_template = [&]() -> const std::vector<ChatMessage>& {
        if (chat_req.tools_json.empty()) return chat_req.messages;
        tool_messages = chat_req.messages;
        std::string tools_sys =
            "You have the following tools available:\n"
            "<tools>\n" + chat_req.tools_json + "\n</tools>\n\n"
            "To call a tool, respond with ONLY a JSON object in the following format, "
            "with no additional text before or after:\n"
            "{\"name\": \"function_name\", \"arguments\": {\"arg1\": \"value1\"}}\n\n"
            "If you need to call multiple tools, respond with one JSON object per tool, "
            "one per line. Do not include any explanation.";
        bool found_sys = false;
        for (auto& m : tool_messages) {
            if (m.role == "system") {
                m.content = m.content + "\n\n" + tools_sys;
                found_sys = true;
                break;
            }
        }
        if (!found_sys) {
            tool_messages.insert(tool_messages.begin(),
                ChatMessage{"system", tools_sys});
        }
        return tool_messages;
    }();

    // If memory store is available, inject relevant context via RAG
    if (memory_ && !chat_req.messages.empty()) {
        // Use the last user message as the query
        std::string query;
        for (const auto& m : chat_req.messages) {
            if (m.role == "user") query = m.content;
        }
        if (!query.empty()) {
            auto memories = memory_->search(query, 3);
            if (!memories.empty()) {
                std::string rag_context = "\n\nRelevant context from previous work:\n";
                for (const auto& mem : memories) {
                    rag_context += "- [" + mem.type + "] ";
                    if (mem.content.size() > 300) {
                        rag_context += mem.content.substr(0, 300) + "...\n";
                    } else {
                        rag_context += mem.content + "\n";
                    }
                }
                // Inject into system message
                bool injected = false;
                for (auto& m : chat_req.messages) {
                    if (m.role == "system") {
                        m.content += rag_context;
                        injected = true;
                        break;
                    }
                }
                if (!injected) {
                    chat_req.messages.insert(chat_req.messages.begin(),
                        ChatMessage{"system", rag_context});
                }
            }
        }
    }

    // Build prompt from messages using model's chat template
    std::string prompt;
    if (model_backend) {
        prompt = model_backend->apply_chat_template(msgs_for_template, true);
    }
    if (prompt.empty()) {
        // Fallback if backend doesn't support templating
        for (const auto& msg : chat_req.messages) {
            if (msg.role == "system") {
                prompt = msg.content + "\n\n" + prompt;
            } else if (msg.role == "user") {
                prompt += "User: " + msg.content + "\n";
            } else if (msg.role == "assistant") {
                prompt += "Assistant: " + msg.content + "\n";
            }
        }
        prompt += "Assistant: ";
    }

    // Streaming response
    if (chat_req.stream) {
        // Send SSE response headers
        sendSseHeaders(client_fd);

        std::string chat_id = generateId();

        // First event: role
        {
            json::Object delta;
            delta["role"] = json::Value("assistant");
            json::Object choice;
            choice["index"] = json::Value(0);
            choice["delta"] = json::Value(std::move(delta));
            json::Array choices;
            choices.push_back(json::Value(std::move(choice)));
            json::Object ev;
            ev["id"] = json::Value(chat_id);
            ev["object"] = json::Value("chat.completion.chunk");
            ev["created"] = json::Value(static_cast<int64_t>(std::time(nullptr)));
            ev["model"] = json::Value(chat_req.model);
            ev["choices"] = json::Value(std::move(choices));
            sendSseEvent(client_fd, json::Value(std::move(ev)).serialize(0));
        }

        int token_count = 0;
        std::string full_content;
        auto on_token = [&](const std::string& piece) {
            full_content += piece;
            // Skip whitespace-only tokens for display
            bool only_ws = true;
            for (char c : piece) { if (c > 0x20) { only_ws = false; break; } }
            if (only_ws) return;

            json::Object delta;
            delta["content"] = json::Value(piece);
            json::Object choice;
            choice["index"] = json::Value(0);
            choice["delta"] = json::Value(std::move(delta));
            json::Array choices;
            choices.push_back(json::Value(std::move(choice)));
            json::Object ev;
            ev["id"] = json::Value(chat_id);
            ev["object"] = json::Value("chat.completion.chunk");
            ev["created"] = json::Value(static_cast<int64_t>(std::time(nullptr)));
            ev["model"] = json::Value(chat_req.model);
            ev["choices"] = json::Value(std::move(choices));
            sendSseEvent(client_fd, json::Value(std::move(ev)).serialize(0));
            ++token_count;
        };

        if (model_backend && model_backend->is_loaded()) {
            model_backend->infer_stream(prompt, on_token, chat_req.max_tokens,
                                        chat_req.temperature, chat_req.top_p);
        } else {
            std::string msg = "No model loaded. Use `oraculo serve -m <path>` to load a model. ";
            on_token(msg);
        }

        // Detect tool calls from buffered content (multi-call support)
        std::vector<ToolCall> detected_tools;
        std::string finish_reason = "stop";
        if (!chat_req.tools_json.empty()) {
            detected_tools = parseToolCalls(full_content, chat_id);
            if (!detected_tools.empty()) {
                finish_reason = "tool_calls";
            }
        }

        // Final event: finish_reason + usage
        {
            json::Object delta;
            if (!detected_tools.empty()) {
                json::Array tcs;
                for (const auto& tc : detected_tools) {
                    json::Object tc_obj;
                    tc_obj["id"] = json::Value(tc.id);
                    tc_obj["type"] = json::Value(tc.type);
                    json::Object fn;
                    fn["name"] = json::Value(tc.name);
                    fn["arguments"] = json::Value(tc.arguments);
                    tc_obj["function"] = json::Value(std::move(fn));
                    tcs.push_back(json::Value(std::move(tc_obj)));
                }
                delta["tool_calls"] = json::Value(std::move(tcs));
                delta["content"] = json::Value(nullptr);
            }
            json::Object choice;
            choice["index"] = json::Value(0);
            choice["delta"] = json::Value(std::move(delta));
            choice["finish_reason"] = json::Value(finish_reason);
            json::Array choices;
            choices.push_back(json::Value(std::move(choice)));
            json::Object ev;
            ev["id"] = json::Value(chat_id);
            ev["object"] = json::Value("chat.completion.chunk");
            ev["created"] = json::Value(static_cast<int64_t>(std::time(nullptr)));
            ev["model"] = json::Value(chat_req.model);
            ev["choices"] = json::Value(std::move(choices));
            if (!chat_req.conversation_id.empty()) {
                ev["conversation_id"] = json::Value(chat_req.conversation_id);
            }
            json::Object usage;
            int ptokens = static_cast<int>(prompt.size() / 4);
            usage["prompt_tokens"] = json::Value(ptokens);
            usage["completion_tokens"] = json::Value(token_count);
            usage["total_tokens"] = json::Value(ptokens + token_count);
            ev["usage"] = json::Value(std::move(usage));
            sendSseEvent(client_fd, json::Value(std::move(ev)).serialize(0));
        }

        // Done marker
        sendSseDone(client_fd);

        // Store conversation history
        {
            auto& history = conversations_[chat_req.conversation_id];
            if (detected_tools.empty()) {
                history.push_back({"assistant", full_content});
            } else {
                std::string tc_json = "[";
                for (size_t i = 0; i < detected_tools.size(); ++i) {
                    if (i > 0) tc_json += ",";
                    tc_json += "{\"name\":\"" + detected_tools[i].name +
                               "\",\"arguments\":" + detected_tools[i].arguments + "}";
                }
                tc_json += "]";
                history.push_back({"assistant", tc_json});
            }
        }

        metrics.trackInference();
        metrics.trackToken(token_count);

        HttpResponse resp;
        resp.streamed = true;
        return resp;
    }

    // Non-streaming response
    auto result = runInference(chat_req);

    if (model_backend && model_backend->is_loaded()) {
        result.content = model_backend->infer(prompt, chat_req.max_tokens);
        result.completion_tokens = chat_req.max_tokens; // approximate

        // Detect tool calls in output (multi-call support)
        if (!chat_req.tools_json.empty()) {
            auto tools = parseToolCalls(result.content, result.id);
            if (!tools.empty()) {
                result.tool_calls = std::move(tools);
                result.finish_reason = "tool_calls";
                // Strip tool call JSON from content
                auto tc_start = result.content.find("{\"name\"");
                if (tc_start != std::string::npos) {
                    result.content = result.content.substr(0, tc_start);
                    while (!result.content.empty() && result.content.back() <= ' ') {
                        result.content.pop_back();
                    }
                }
            }
        }
    }

    result.model = chat_req.model;
    result.prompt_tokens = static_cast<int>(prompt.size() / 4);
    result.conversation_id = chat_req.conversation_id;

    // Store conversation history
    {
        auto& history = conversations_[chat_req.conversation_id];
        // Append user messages and assistant response
        if (result.tool_calls.empty()) {
            history.push_back({"assistant", result.content});
        } else {
            // For tool calls, store the tool call info as content
            std::string tc_json = "[";
            for (size_t i = 0; i < result.tool_calls.size(); ++i) {
                if (i > 0) tc_json += ",";
                tc_json += "{\"name\":\"" + result.tool_calls[i].name +
                           "\",\"arguments\":" + result.tool_calls[i].arguments + "}";
            }
            tc_json += "]";
            history.push_back({"assistant", tc_json});
        }
    }

    metrics.trackInference();
    metrics.trackToken(result.prompt_tokens + result.completion_tokens);

    HttpResponse resp;
    resp.body = formatChatResponse(result);
    return resp;
}

// ─── Metrics ─────────────────────────────────────────────────────────────────

HttpResponse ServeHandler::handleMetrics() {
    metrics.poll();
    HttpResponse resp;
    resp.content_type = "text/plain; version=0.0.4";
    resp.body = metrics.toPrometheus();
    return resp;
}

// ─── Inference ──────────────────────────────────────────────────────────────

ChatResponse ServeHandler::runInference(const ChatRequest& req) {
    ChatResponse resp;
    resp.id = generateId();
    resp.model = req.model;

    // Check if we can optimize
    auto snap = mem_mgr_.pollResources();
    if (snap.ram_usage_ratio() > 0.95) {
        LOG_WARN("Critical memory: %.1f%% — consider unloading other models", snap.ram_usage_ratio() * 100);
    }

    return resp;
}

// ─── JSON Formatting ─────────────────────────────────────────────────────────

std::string ServeHandler::formatChatResponse(const ChatResponse& resp) {
    json::Object obj;
    obj["id"] = json::Value(resp.id);
    obj["object"] = json::Value("chat.completion");
    obj["created"] = json::Value(static_cast<int64_t>(std::time(nullptr)));
    obj["model"] = json::Value(resp.model);
    if (!resp.conversation_id.empty()) {
        obj["conversation_id"] = json::Value(resp.conversation_id);
    }

    json::Array choices;
    json::Object choice;
    choice["index"] = json::Value(0);

    json::Object message;
    message["role"] = json::Value("assistant");
    if (resp.tool_calls.empty()) {
        message["content"] = json::Value(resp.content);
    } else {
        message["content"] = json::Value(nullptr);
        json::Array tcs;
        for (const auto& tc : resp.tool_calls) {
            json::Object tc_obj;
            tc_obj["id"] = json::Value(tc.id);
            tc_obj["type"] = json::Value(tc.type);
            json::Object fn;
            fn["name"] = json::Value(tc.name);
            fn["arguments"] = json::Value(tc.arguments);
            tc_obj["function"] = json::Value(std::move(fn));
            tcs.push_back(json::Value(std::move(tc_obj)));
        }
        message["tool_calls"] = json::Value(std::move(tcs));
    }
    choice["message"] = json::Value(std::move(message));
    choice["finish_reason"] = json::Value(resp.finish_reason);

    choices.push_back(json::Value(std::move(choice)));
    obj["choices"] = json::Value(std::move(choices));

    json::Object usage;
    usage["prompt_tokens"] = json::Value(resp.prompt_tokens);
    usage["completion_tokens"] = json::Value(resp.completion_tokens);
    usage["total_tokens"] = json::Value(resp.prompt_tokens + resp.completion_tokens);
    obj["usage"] = json::Value(std::move(usage));

    return json::Value(std::move(obj)).serialize(2);
}

std::string ServeHandler::formatModelsResponse() {
    json::Object obj;
    obj["object"] = json::Value("list");

    json::Array data;
    for (const auto& [name, backend] : backends_) {
        if (backend && backend->is_loaded()) {
            json::Object model;
            model["id"] = json::Value(name);
            model["object"] = json::Value("model");
            model["created"] = json::Value(static_cast<int64_t>(std::time(nullptr)));
            model["owned_by"] = json::Value("oraculo");
            model["architecture"] = json::Value(backend->architecture());
            data.push_back(json::Value(std::move(model)));
        }
    }
    obj["data"] = json::Value(std::move(data));

    return json::Value(std::move(obj)).serialize(2);
}

std::string ServeHandler::generateId() {
    static int counter = 0;
    std::ostringstream oss;
    oss << "chatcmpl-" << std::hex << std::time(nullptr) << std::dec << (counter++);
    return oss.str();
}

// ─── Tool Call Parser ──────────────────────────────────────────────────────────

std::vector<ToolCall> parseToolCalls(const std::string& content,
                                     const std::string& id_prefix) {
    std::vector<ToolCall> results;
    if (content.empty()) return results;

    // Strategy: find JSON objects that contain "name" and "arguments" keys.
    // Walk through content finding brace-delimited JSON objects.
    size_t pos = 0;
    while (pos < content.size()) {
        // Find the next '{' that's followed somewhere by "name"
        auto brace = content.find('{', pos);
        if (brace == std::string::npos) break;

        // Quick check: does this region contain "name"?
        auto name_pos = content.find("\"name\"", brace);
        if (name_pos == std::string::npos || name_pos > brace + 500) {
            pos = brace + 1;
            continue;
        }

        // Count braces to find matching '}'
        int depth = 0;
        size_t end = brace;
        for (; end < content.size(); ++end) {
            if (content[end] == '{') ++depth;
            else if (content[end] == '}') {
                --depth;
                if (depth == 0) break;
            }
        }
        if (depth != 0) { pos = brace + 1; continue; }

        std::string candidate = content.substr(brace, end - brace + 1);
        try {
            json::Value jv = json::parse(candidate);
            if (!jv.is_object()) { pos = brace + 1; continue; }
            auto obj = jv.as_object();
            auto it_name = obj.find("name");
            auto it_args = obj.find("arguments");
            if (it_name == obj.end() || it_args == obj.end()) {
                pos = brace + 1;
                continue;
            }
            if (!it_name->second.is_string()) { pos = brace + 1; continue; }
            ToolCall tc;
            tc.id = "call_" + id_prefix + "_" + std::to_string(results.size());
            tc.name = it_name->second.as_string();
            tc.arguments = it_args->second.serialize(0);
            results.push_back(std::move(tc));
        } catch (...) {
            // Not valid JSON — skip and continue
        }
        pos = end + 1;
    }
    return results;
}

// ─── SSE Helpers ──────────────────────────────────────────────────────────────

void ServeHandler::sendSseHeaders(int client_fd, int status_code) {
    std::ostringstream resp;
    resp << "HTTP/1.1 " << status_code << " OK\r\n"
         << "Content-Type: text/event-stream\r\n"
         << "Cache-Control: no-cache\r\n"
         << "Connection: keep-alive\r\n"
         << "Access-Control-Allow-Origin: *\r\n"
         << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
         << "Access-Control-Allow-Headers: Content-Type, Authorization\r\n"
         << "\r\n";
    std::string out = resp.str();
    ::write(client_fd, out.data(), out.size());
}

void ServeHandler::sendSseEvent(int client_fd, const std::string& event_data) {
    std::string out = "data: " + event_data + "\n\n";
    ::write(client_fd, out.data(), out.size());
}

void ServeHandler::sendSseDone(int client_fd) {
    std::string out = "data: [DONE]\n\n";
    ::write(client_fd, out.data(), out.size());
}

} // namespace oraculo
