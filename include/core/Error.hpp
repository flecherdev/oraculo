#pragma once

#include <string>
#include <stdexcept>
#include <system_error>

namespace oraculo {

enum class ErrorCode {
    Success = 0,
    OutOfMemory,
    DeviceNotFound,
    ModelNotLoaded,
    SkillExecutionFailed,
    AgentHalted,
    ResourceExhausted,
    InvalidConfig,
    UnsupportedDevice,
    Timeout,
    InternalError
};

class Error : public std::runtime_error {
public:
    explicit Error(ErrorCode code, const std::string& message)
        : std::runtime_error(message), code_(code) {}

    ErrorCode code() const { return code_; }
    std::string error_code_name() const {
        switch (code_) {
            case ErrorCode::Success: return "Success";
            case ErrorCode::OutOfMemory: return "OutOfMemory";
            case ErrorCode::DeviceNotFound: return "DeviceNotFound";
            case ErrorCode::ModelNotLoaded: return "ModelNotLoaded";
            case ErrorCode::SkillExecutionFailed: return "SkillExecutionFailed";
            case ErrorCode::AgentHalted: return "AgentHalted";
            case ErrorCode::ResourceExhausted: return "ResourceExhausted";
            case ErrorCode::InvalidConfig: return "InvalidConfig";
            case ErrorCode::UnsupportedDevice: return "UnsupportedDevice";
            case ErrorCode::Timeout: return "Timeout";
            case ErrorCode::InternalError: return "InternalError";
        }
        return "Unknown";
    }

private:
    ErrorCode code_;
};

#define ORACULO_THROW(code, msg) throw Error(ErrorCode::code, msg)
#define ORACULO_ASSERT(cond, code, msg) \
    do { if (!(cond)) ORACULO_THROW(code, msg); } while(false)

} // namespace oraculo
