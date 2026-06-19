#pragma once

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>
#include <atomic>
#include "core/Types.hpp"
#include "skills/ISkill.hpp"

namespace oraculo {

struct OrchestrationContext {
    ResourceSnapshot resources;
    ModelMetrics metrics;
    std::string model_path;
    std::unordered_map<std::string, SkillResult> skill_results;
    bool halt_requested{false};
};

class Agent {
public:
    Agent(std::string name, AgentPriority priority = AgentPriority::Normal);
    virtual ~Agent() = default;

    Agent(const Agent&) = delete;
    Agent& operator=(const Agent&) = delete;
    Agent(Agent&&) = delete;
    Agent& operator=(Agent&&) = delete;

    virtual void execute(OrchestrationContext& ctx) = 0;
    virtual void halt();
    virtual ResourceScore evaluateResourceFit(const ResourceSnapshot& resources) const;

    void attachSkill(SkillPtr skill);
    SkillPtr detachSkill(const std::string& skill_name);
    ISkill* getSkill(const std::string& skill_name) const;

    const std::string& name() const { return name_; }
    AgentPriority priority() const { return priority_; }
    AgentStatus status() const { return status_.load(); }
    void setStatus(AgentStatus s) { status_.store(s); }

protected:
    SkillResult executeSkill(ISkill& skill, const OrchestrationContext& ctx);

    std::string name_;
    AgentPriority priority_;
    std::atomic<AgentStatus> status_{AgentStatus::Idle};
    std::vector<SkillPtr> skills_;
};

using AgentPtr = std::shared_ptr<Agent>;

} // namespace oraculo
