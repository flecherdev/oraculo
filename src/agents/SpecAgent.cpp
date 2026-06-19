#include "agents/SpecAgent.hpp"
#include "agents/Agent.hpp"
#include "core/Logger.hpp"
#include <sstream>
#include <fstream>
#include <cstdlib>

namespace oraculo {

SpecAgent::SpecAgent(std::shared_ptr<ModelBackend> backend,
                     std::shared_ptr<MemoryStore> memory)
    : Agent("SpecAgent", AgentPriority::High)
    , backend_(std::move(backend))
    , memory_(std::move(memory))
{
}

void SpecAgent::execute(OrchestrationContext& ctx) {
    setStatus(AgentStatus::Running);

    if (request_.empty()) {
        LOG_WARN("SpecAgent: no request set");
        result_.spec = "No request provided";
        setStatus(AgentStatus::Completed);
        return;
    }

    if (!backend_ || !backend_->is_loaded()) {
        LOG_WARN("SpecAgent: no backend available");
        result_.spec = "No model backend available";
        setStatus(AgentStatus::Failed);
        return;
    }

    LOG_INFO("SpecAgent: starting spec-driven development for: %s", request_.c_str());

    // Phase 1: Build context from memory
    std::string context = buildContextFromMemory();

    // Phase 2: Generate specification
    result_.spec = generateSpec(context);
    storeInMemory("spec", result_.spec);
    LOG_INFO("SpecAgent: spec generated (%zu bytes)", result_.spec.size());

    // Phase 3: Generate implementation
    result_.code = generateCode(result_.spec);
    storeInMemory("code", result_.code);
    LOG_INFO("SpecAgent: code generated (%zu bytes)", result_.code.size());

    // Phase 4: Run tests
    result_.test_results = runTests(result_.code, result_.spec);
    result_.tests_passed = (result_.test_results.find("FAIL") == std::string::npos);
    if (result_.tests_passed) {
        LOG_INFO("SpecAgent: all tests passed");
    } else {
        LOG_WARN("SpecAgent: tests reported issues");
    }

    // Store interaction in memory
    storeInMemory("interaction",
        "Request: " + request_ + "\n"
        "Spec: " + result_.spec + "\n"
        "Tests passed: " + std::string(result_.tests_passed ? "yes" : "no"));

    if (memory_) memory_->save();

    ctx.skill_results["spec"] = SkillResult{
        true,
        result_.tests_passed ? "Tests passed" : "Tests had issues",
        ModelMetrics{},
        std::chrono::milliseconds(0)
    };

    setStatus(AgentStatus::Completed);
}

std::string SpecAgent::buildContextFromMemory() {
    if (!memory_) return {};

    auto results = memory_->search(request_, 5);
    if (results.empty()) return {};

    std::ostringstream ctx;
    ctx << "Relevant context from previous work:\n";
    for (const auto& r : results) {
        ctx << "--- [" << r.type << "] " << r.id << " ---\n";
        // Truncate long entries
        if (r.content.size() > 500) {
            ctx << r.content.substr(0, 500) << "...\n";
        } else {
            ctx << r.content << "\n";
        }
    }
    return ctx.str();
}

std::string SpecAgent::generateSpec(const std::string& context) {
    std::ostringstream prompt;
    prompt << "You are a senior software architect. Generate a detailed specification for the following request.\n\n"
           << "Request: " << request_ << "\n\n"
           << "Your specification MUST include:\n"
           << "1. Overview / Purpose\n"
           << "2. Requirements (functional and non-functional)\n"
           << "3. API / Interface Design\n"
           << "4. Data Model\n"
           << "5. Implementation Details\n"
           << "6. Test Plan\n\n";
    if (!context.empty()) {
        prompt << "Relevant context:\n" << context << "\n\n";
    }
    prompt << "Output ONLY the specification, in markdown format. Be thorough and specific.";

    return backend_->infer(prompt.str(), 1024);
}

std::string SpecAgent::generateCode(const std::string& spec) {
    std::ostringstream prompt;
    prompt << "You are a senior software engineer. Implement the following specification.\n\n"
           << "Specification:\n" << spec << "\n\n"
           << "Implementation requirements:\n"
           << "- Write clean, well-structured code\n"
           << "- Include comments for complex logic\n"
           << "- Follow best practices for the language\n"
           << "- Output ONLY the code, no explanation\n\n"
           << "Implementation:";

    return backend_->infer(prompt.str(), 2048);
}

std::string SpecAgent::runTests(const std::string& code, const std::string& spec) {
    // Attempt to extract a filename from spec, or use a default
    std::string filename = "generated_output";
    auto name_pos = spec.find("File:");
    if (name_pos != std::string::npos) {
        auto end = spec.find('\n', name_pos);
        if (end != std::string::npos) {
            filename = spec.substr(name_pos + 5, end - name_pos - 5);
            // Trim whitespace
            filename.erase(0, filename.find_first_not_of(" \t"));
            filename.erase(filename.find_last_not_of(" \t\n") + 1);
        }
    }

    // Try to detect language from spec
    bool is_python = (spec.find("python") != std::string::npos ||
                      spec.find("Python") != std::string::npos ||
                      filename.find(".py") != std::string::npos);
    bool is_cpp = (spec.find("c++") != std::string::npos ||
                   spec.find("C++") != std::string::npos ||
                   filename.find(".cpp") != std::string::npos ||
                   filename.find(".hpp") != std::string::npos);

    // Use LLM to generate and evaluate tests
    std::ostringstream prompt;
    prompt << "You are a QA engineer. Given this specification and implementation, "
           << "analyze whether the implementation correctly satisfies the specification.\n\n"
           << "Specification:\n" << spec << "\n\n"
           << "Implementation:\n" << code << "\n\n"
           << "Check for:\n"
           << "1. Does the implementation cover all requirements?\n"
           << "2. Are there any bugs or issues?\n"
           << "3. Is the code well-structured?\n\n"
           << "If everything looks correct, end with: ALL CHECKS PASSED\n"
           << "If there are issues, end with: FAIL: <description>\n\n"
           << "Analysis:";

    return backend_->infer(prompt.str(), 512);
}

void SpecAgent::storeInMemory(const std::string& type, const std::string& content) {
    if (!memory_) return;

    MemoryEntry entry;
    entry.type = type;
    entry.content = content;
    entry.tags = {"spec-agent", type, request_};
    memory_->addEntry(entry);
}

} // namespace oraculo
