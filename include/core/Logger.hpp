#pragma once

#include <string>
#include <cstdio>
#include <ctime>
#include <cstdarg>
#include <mutex>

namespace oraculo {

enum class LogLevel {
    DEBUG = 0,
    INFO  = 1,
    WARN  = 2,
    ERROR = 3
};

enum class LogFormat {
    TEXT = 0,
    JSON = 1
};

class Logger {
public:
    static Logger& instance() {
        static Logger inst;
        return inst;
    }

    void set_level(LogLevel level) { level_ = level; }
    LogLevel level() const { return level_; }

    void set_format(LogFormat fmt) { format_ = fmt; }
    LogFormat format() const { return format_; }

    void log(LogLevel level, const char* file, int line, const char* fmt, ...) {
        if (level < level_) return;

        std::lock_guard<std::mutex> lock(mtx_);

        const char* label = "";
        switch (level) {
            case LogLevel::DEBUG: label = "DEBUG"; break;
            case LogLevel::INFO:  label = "INFO";  break;
            case LogLevel::WARN:  label = "WARN";  break;
            case LogLevel::ERROR: label = "ERROR"; break;
        }

        std::time_t t = std::time(nullptr);
        char ts[20] = {};
        std::strftime(ts, sizeof(ts), "%Y-%m-%dT%H:%M:%S", std::localtime(&t));

        va_list args;
        va_start(args, fmt);

        if (format_ == LogFormat::JSON) {
            // JSON log line
            fprintf(stderr, "{\"level\":\"%s\",\"timestamp\":\"%s\",\"file\":\"%s\",\"line\":%d,\"message\":\"",
                    label, ts, file, line);
            vfprintf(stderr, fmt, args);
            fprintf(stderr, "\"}\n");
        } else {
            fprintf(stderr, "[%s] %-5s %s:%d: ", ts, label, file, line);
            vfprintf(stderr, fmt, args);
            fprintf(stderr, "\n");
        }

        va_end(args);
    }

private:
    Logger() : level_(LogLevel::INFO), format_(LogFormat::TEXT) {}
    std::mutex mtx_;
    LogLevel level_;
    LogFormat format_;
};

} // namespace oraculo

#define LOG_DEBUG(...)  ::oraculo::Logger::instance().log(::oraculo::LogLevel::DEBUG, __FILE__, __LINE__, __VA_ARGS__)
#define LOG_INFO(...)   ::oraculo::Logger::instance().log(::oraculo::LogLevel::INFO,  __FILE__, __LINE__, __VA_ARGS__)
#define LOG_WARN(...)   ::oraculo::Logger::instance().log(::oraculo::LogLevel::WARN,  __FILE__, __LINE__, __VA_ARGS__)
#define LOG_ERROR(...)  ::oraculo::Logger::instance().log(::oraculo::LogLevel::ERROR, __FILE__, __LINE__, __VA_ARGS__)
