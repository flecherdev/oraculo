#pragma once

#include "agents/Agent.hpp"
#include "core/ModelBackend.hpp"
#include "core/MemoryStore.hpp"
#include <memory>

namespace oraculo {

struct SpecResult {
    std::string spec;
    std::string code;
    std::string test_results;
    bool tests_passed{false};
    std::vector<std::string> files_written;
};

class SpecAgent : public Agent {
public:
    explicit SpecAgent(std::shared_ptr<ModelBackend> backend = nullptr,
                       std::shared_ptr<MemoryStore> memory = nullptr);

    void execute(OrchestrationContext& ctx) override;

    void setRequest(const std::string& request) { request_ = request; }
    const std::string& request() const { return request_; }

    void setBackend(std::shared_ptr<ModelBackend> backend) { backend_ = std::move(backend); }
    void setMemory(std::shared_ptr<MemoryStore> memory) { memory_ = std::move(memory); }

    const SpecResult& result() const { return result_; }
    SpecResult& mutableResult() { return result_; }

private:
    std::string request_;
    std::shared_ptr<ModelBackend> backend_;
    std::shared_ptr<MemoryStore> memory_;
    SpecResult result_;

    std::string generateSpec(const std::string& context);
    std::string generateCode(const std::string& spec);
    std::string runTests(const std::string& code, const std::string& spec);
    std::string buildContextFromMemory();
    void storeInMemory(const std::string& type, const std::string& content);
};

} // namespace oraculo
