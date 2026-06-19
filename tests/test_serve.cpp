#include <gtest/gtest.h>
#include <thread>
#include <chrono>
#include <cstring>
#include <sstream>

// Socket headers
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "core/Serve.hpp"

using namespace oraculo;

static int connectTo(const std::string& host, int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    struct sockaddr_in addr;
    std::memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    ::inet_pton(AF_INET, host.c_str(), &addr.sin_addr);

    if (::connect(fd, (struct sockaddr*)&addr, sizeof(addr)) < 0) {
        ::close(fd);
        return -1;
    }
    return fd;
}

static std::string httpGet(const std::string& host, int port,
                            const std::string& path) {
    int fd = connectTo(host, port);
    if (fd < 0) return "";

    std::ostringstream req;
    req << "GET " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Connection: close\r\n"
        << "\r\n";

    std::string req_str = req.str();
    ::write(fd, req_str.data(), req_str.size());

    std::string raw;
    char buf[4096];
    int n;
    while ((n = static_cast<int>(::read(fd, buf, sizeof(buf) - 1))) > 0) {
        buf[n] = '\0';
        raw += buf;
    }

    ::close(fd);
    return raw;
}

static std::string httpPost(const std::string& host, int port,
                             const std::string& path, const std::string& body) {
    int fd = connectTo(host, port);
    if (fd < 0) return "";

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "\r\n"
        << body;

    std::string req_str = req.str();
    ::write(fd, req_str.data(), req_str.size());

    std::string raw;
    char buf[4096];
    int n;
    while ((n = static_cast<int>(::read(fd, buf, sizeof(buf) - 1))) > 0) {
        buf[n] = '\0';
        raw += buf;
    }

    ::close(fd);
    return raw;
}

static std::string httpPostSse(const std::string& host, int port,
                                const std::string& path, const std::string& body) {
    int fd = connectTo(host, port);
    if (fd < 0) return "";

    std::ostringstream req;
    req << "POST " << path << " HTTP/1.1\r\n"
        << "Host: " << host << ":" << port << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "\r\n"
        << body;

    std::string req_str = req.str();
    ::write(fd, req_str.data(), req_str.size());

    // For SSE, read until [DONE]
    std::string raw;
    char buf[4096];
    int n;
    auto timeout = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (std::chrono::steady_clock::now() < timeout) {
        n = static_cast<int>(::read(fd, buf, sizeof(buf) - 1));
        if (n > 0) {
            buf[n] = '\0';
            raw += buf;
            if (raw.find("data: [DONE]") != std::string::npos) break;
        } else if (n == 0) {
            break;
        }
    }

    ::close(fd);
    return raw;
}

TEST(ServeTest, HealthCheck) {
    int port = 9091;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string resp = httpGet("127.0.0.1", port, "/health");
    server.stop();
    t.join();

    EXPECT_FALSE(resp.empty());
    EXPECT_NE(resp.find("200 OK"), std::string::npos) << "Response: " << resp;
}

TEST(ServeTest, ChatCompletionsNonStream) {
    int port = 9092;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string body = R"({"model":"test","messages":[{"role":"user","content":"hi"}]})";
    std::string resp = httpPost("127.0.0.1", port, "/v1/chat/completions", body);
    server.stop();
    t.join();

    EXPECT_FALSE(resp.empty()) << "Response: " << resp;
    EXPECT_NE(resp.find("200 OK"), std::string::npos) << "Response: " << resp;
    EXPECT_NE(resp.find("chat.completion"), std::string::npos) << "Response: " << resp;
}

TEST(ServeTest, ChatCompletionsStream) {
    int port = 9093;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string body = R"({"model":"test","stream":true,"messages":[{"role":"user","content":"hi"}]})";
    std::string resp = httpPostSse("127.0.0.1", port, "/v1/chat/completions", body);
    server.stop();
    t.join();

    EXPECT_FALSE(resp.empty()) << "Got empty SSE response";
    EXPECT_NE(resp.find("text/event-stream"), std::string::npos)
        << "Missing event-stream content type. Resp: " << resp;
    EXPECT_NE(resp.find("data: [DONE]"), std::string::npos)
        << "Missing [DONE] marker. Resp: " << resp;
    EXPECT_NE(resp.find("chat.completion.chunk"), std::string::npos)
        << "Missing chunk object type. Resp: " << resp;
}

TEST(ServeTest, ChatCompletionsStreamMultipleEvents) {
    int port = 9094;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string body = R"({"model":"test","stream":true,"messages":[{"role":"user","content":"hello"}]})";
    std::string resp = httpPostSse("127.0.0.1", port, "/v1/chat/completions", body);
    server.stop();
    t.join();

    // Count "data: " lines for events (excluding [DONE])
    int event_count = 0;
    size_t pos = 0;
    while ((pos = resp.find("data: {", pos)) != std::string::npos) {
        ++event_count;
        ++pos;
    }
    EXPECT_GE(event_count, 2) << "Expected at least 2 SSE events, got " << event_count
                               << ". Resp: " << resp;
}

TEST(ServeTest, ChatCompletionsStreamInvalidJson) {
    int port = 9095;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string body = "not json";
    std::string resp = httpPost("127.0.0.1", port, "/v1/chat/completions", body);
    server.stop();
    t.join();

    EXPECT_FALSE(resp.empty()) << "Response: " << resp;
    EXPECT_NE(resp.find("400 Bad Request"), std::string::npos) << "Response: " << resp;
    EXPECT_NE(resp.find("invalid_json"), std::string::npos) << "Response: " << resp;
}

TEST(ServeTest, ChatCompletionsStreamNoMessages) {
    int port = 9096;
    ServeHandler server(port);

    std::thread t([&] { server.start(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));

    std::string body = R"({"model":"test","stream":true})";
    std::string resp = httpPostSse("127.0.0.1", port, "/v1/chat/completions", body);
    server.stop();
    t.join();

    EXPECT_FALSE(resp.empty()) << "Response: " << resp;
    EXPECT_NE(resp.find("data: [DONE]"), std::string::npos) << "Response: " << resp;
}
