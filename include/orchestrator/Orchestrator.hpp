#pragma once

#include <vector>
#include <memory>
#include <functional>
#include "core/Types.hpp"
#include "core/Error.hpp"
#include "agents/Agent.hpp"
#include "memory/MemoryManager.hpp"
#include "DecisionEngine.hpp"
#include "WorkflowGraph.hpp"

namespace oraculo {

class Orchestrator {
public:
    explicit Orchestrator(std::unique_ptr<MemoryManager> mem_mgr);
    ~Orchestrator();

    Orchestrator(const Orchestrator&) = delete;
    Orchestrator& operator=(const Orchestrator&) = delete;
    Orchestrator(Orchestrator&&) = default;
    Orchestrator& operator=(Orchestrator&&) = default;

    void registerAgent(AgentPtr agent);
    void deregisterAgent(const std::string& agent_name);
    AgentPtr getAgent(const std::string& agent_name) const;

    void runWorkflow(const WorkflowSpec& spec);
    void haltWorkflow();
    bool isRunning() const { return running_; }

    void onResourceChange(const ResourceSnapshot& snapshot);
    void onModelMetricsUpdate(const ModelMetrics& metrics);

    OptimizationPlan proposeOptimization();
    void applyOptimization(const OptimizationPlan& plan);

    MemoryManager* memoryManager() const { return memory_manager_.get(); }
    const ResourceSnapshot& currentResources() const { return current_resources_; }
    const ModelMetrics& currentMetrics() const { return current_metrics_; }
    DecisionEngine& decisionEngine() { return decision_engine_; }
    const DecisionEngine& decisionEngine() const { return decision_engine_; }

    using ResourceCallback = std::function<void(const ResourceSnapshot&)>;
    using MetricCallback = std::function<void(const ModelMetrics&)>;
    using ErrorCallback = std::function<void(const Error&)>;

    void onResourceUpdate(ResourceCallback cb);
    void onMetricUpdate(MetricCallback cb);
    void onError(ErrorCallback cb);

private:
    void evaluateConstraints();
    void scheduleAgents();
    void selectOptimalSkills();
    void notifyResourceCallbacks();
    void notifyMetricCallbacks();
    void executeAgentSequence(const std::vector<std::string>& sequence);
    void executeAgentSequenceParallel(const std::vector<std::string>& sequence);
    void continuousMonitoringLoop(const WorkflowSpec& spec);

    std::unique_ptr<MemoryManager> memory_manager_;
    std::vector<AgentPtr> agents_;
    ResourceSnapshot current_resources_;
    ModelMetrics current_metrics_;
    DecisionEngine decision_engine_;
    WorkflowGraph workflow_graph_;
    bool running_{false};

    std::vector<ResourceCallback> resource_callbacks_;
    std::vector<MetricCallback> metric_callbacks_;
    std::vector<ErrorCallback> error_callbacks_;
};

} // namespace oraculo
