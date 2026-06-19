#include "orchestrator/Orchestrator.hpp"
#include "agents/OptimizationAgent.hpp"
#include "agents/LoadingAgent.hpp"
#include "core/Logger.hpp"
#include <algorithm>
#include <thread>
#include <map>
#include <set>

namespace oraculo {

Orchestrator::Orchestrator(std::unique_ptr<MemoryManager> mem_mgr)
    : memory_manager_(std::move(mem_mgr)) {
    LOG_INFO("Orchestrator initialized");
}

Orchestrator::~Orchestrator() {
    haltWorkflow();
    LOG_INFO("Orchestrator destroyed");
}

void Orchestrator::registerAgent(AgentPtr agent) {
    agents_.push_back(std::move(agent));
}

void Orchestrator::deregisterAgent(const std::string& agent_name) {
    auto it = std::remove_if(agents_.begin(), agents_.end(),
        [&](const AgentPtr& a) { return a->name() == agent_name; });
    agents_.erase(it, agents_.end());
}

AgentPtr Orchestrator::getAgent(const std::string& agent_name) const {
    for (const auto& agent : agents_) {
        if (agent->name() == agent_name) return agent;
    }
    return nullptr;
}

void Orchestrator::runWorkflow(const WorkflowSpec& spec) {
    running_ = true;
    LOG_INFO("Workflow started: %s monitoring, %zu agents",
             spec.continuous_monitoring ? "continuous" : "one-shot",
             spec.agent_sequence.size());

    if (spec.continuous_monitoring) {
        continuousMonitoringLoop(spec);
        return;
    }

    current_resources_ = memory_manager_->pollResources();
    LOG_INFO("Initial resources: %.1f%% RAM used, %.1f%% CPU",
             current_resources_.ram_usage_ratio() * 100,
             current_resources_.cpu_utilization * 100);
    evaluateConstraints();
    selectOptimalSkills();

    if (spec.parallel_execution) {
        executeAgentSequenceParallel(spec.agent_sequence);
    } else {
        executeAgentSequence(spec.agent_sequence);
    }

    running_ = false;
    LOG_INFO("Workflow completed");
}

void Orchestrator::haltWorkflow() {
    running_ = false;
    for (auto& agent : agents_) {
        agent->halt();
    }
}

void Orchestrator::onResourceChange(const ResourceSnapshot& snapshot) {
    current_resources_ = snapshot;
    notifyResourceCallbacks();
    LOG_DEBUG("Resource update: RAM %.1f%%, VRAM %.1f%%, CPU %.1f%%, GPU %.1f%%",
              snapshot.ram_usage_ratio() * 100,
              snapshot.vram_total > 0 ? snapshot.vram_usage_ratio() * 100 : 0,
              snapshot.cpu_utilization * 100,
              snapshot.gpu_utilization * 100);
}

void Orchestrator::onModelMetricsUpdate(const ModelMetrics& metrics) {
    current_metrics_ = metrics;
    notifyMetricCallbacks();
    evaluateConstraints();
}

OptimizationPlan Orchestrator::proposeOptimization() {
    auto decision = decision_engine_.decide(current_resources_, current_metrics_);
    if (decision.action != OptimizationType::None) {
        return decision_engine_.buildPlan(decision, current_metrics_);
    }
    return {};
}

void Orchestrator::applyOptimization(const OptimizationPlan& plan) {
    // Snapshot before for feedback
    ResourceSnapshot res_before = current_resources_;
    ModelMetrics met_before = current_metrics_;

    // LayerOffload is handled directly via the model backend, not through skills
    if (plan.type == OptimizationType::LayerOffload) {
        auto* load_agent = dynamic_cast<LoadingAgent*>(getAgent("LoadingAgent").get());
        if (load_agent) {
            LOG_INFO("Applying LayerOffload plan: n_gpu_layers=%d", plan.n_gpu_layers);
            load_agent->setOffloadLayers(
                plan.n_gpu_layers < 0 ? static_cast<size_t>(-1) : static_cast<size_t>(plan.n_gpu_layers));
            OrchestrationContext ctx;
            ctx.resources = current_resources_;
            ctx.metrics = current_metrics_;
            load_agent->execute(ctx);
            current_metrics_ = ctx.metrics;
        } else {
            LOG_WARN("No LoadingAgent available for LayerOffload");
        }
    } else {
        for (auto& agent : agents_) {
            if (auto* opt = dynamic_cast<OptimizationAgent*>(agent.get())) {
                OrchestrationContext ctx;
                ctx.resources = current_resources_;
                ctx.metrics = current_metrics_;
                agent->execute(ctx);
                current_metrics_ = ctx.metrics;
                break;
            }
        }
    }

    // Poll fresh resources after optimization
    current_resources_ = memory_manager_->pollResources();

    // Record feedback
    decision_engine_.recordOutcome(plan, res_before, current_resources_,
                                    met_before, current_metrics_);
    notifyMetricCallbacks();
}

void Orchestrator::onResourceUpdate(ResourceCallback cb) {
    resource_callbacks_.push_back(std::move(cb));
}

void Orchestrator::onMetricUpdate(MetricCallback cb) {
    metric_callbacks_.push_back(std::move(cb));
}

void Orchestrator::onError(ErrorCallback cb) {
    error_callbacks_.push_back(std::move(cb));
}

void Orchestrator::evaluateConstraints() {
    auto decisions = decision_engine_.evaluateConstraints(current_resources_, current_metrics_);

    for (const auto& d : decisions) {
        if (d.action != OptimizationType::None) {
            auto plan = decision_engine_.buildPlan(d, current_metrics_);
            applyOptimization(plan);
        }
    }
}



void Orchestrator::scheduleAgents() {
    std::sort(agents_.begin(), agents_.end(),
        [](const AgentPtr& a, const AgentPtr& b) {
            return static_cast<int>(a->priority()) > static_cast<int>(b->priority());
        });
}

void Orchestrator::selectOptimalSkills() {
    for (auto& agent : agents_) {
        auto fit = agent->evaluateResourceFit(current_resources_);
        if (fit < 0.3) {
            agent->setStatus(AgentStatus::Blocked);
        }
    }
}

void Orchestrator::notifyResourceCallbacks() {
    for (auto& cb : resource_callbacks_) {
        cb(current_resources_);
    }
}

void Orchestrator::notifyMetricCallbacks() {
    for (auto& cb : metric_callbacks_) {
        cb(current_metrics_);
    }
}

void Orchestrator::executeAgentSequence(const std::vector<std::string>& sequence) {
    for (const auto& agent_name : sequence) {
        if (!running_) break;

        auto agent = getAgent(agent_name);
        if (!agent || agent->status() == AgentStatus::Blocked) continue;

        OrchestrationContext ctx;
        ctx.resources = current_resources_;
        ctx.metrics = current_metrics_;
        ctx.halt_requested = !running_;

        agent->execute(ctx);
        current_metrics_ = ctx.metrics;
        notifyMetricCallbacks();
    }
}

void Orchestrator::executeAgentSequenceParallel(const std::vector<std::string>& sequence) {
    // Populate graph if needed
    for (const auto& name : sequence) {
        auto it = workflow_graph_.nodes().find(name);
        if (it == workflow_graph_.nodes().end()) {
            WorkflowNode node;
            node.agent_name = name;
            workflow_graph_.addNode(node);
        }
    }

    // in_degree = how many dependencies are not yet satisfied
    std::map<std::string, int> in_degree;
    std::map<std::string, std::vector<std::string>> dependents;

    for (const auto& [name, node] : workflow_graph_.nodes()) {
        in_degree[name] = 0;
    }
    for (const auto& [name, node] : workflow_graph_.nodes()) {
        for (const auto& dep : node.depends_on) {
            if (in_degree.count(dep)) {
                dependents[dep].push_back(name);
                in_degree[name]++;
            }
        }
    }

    std::set<std::string> completed;
    std::set<std::string> blocked_skipped;
    std::set<std::string> in_progress;

    auto all_done = [&]() {
        return completed.size() + blocked_skipped.size() >= sequence.size();
    };

    while (!all_done()) {
        // Find agents with no unmet dependencies that haven't been started
        std::vector<std::string> ready;
        for (const auto& name : sequence) {
            if (in_degree[name] == 0 && !in_progress.count(name)
                && !completed.count(name) && !blocked_skipped.count(name))
            {
                auto agent = getAgent(name);
                if (agent && agent->status() != AgentStatus::Blocked) {
                    ready.push_back(name);
                } else {
                    // Blocked or missing — skip and notify dependents
                    blocked_skipped.insert(name);
                    for (const auto& dep : dependents[name]) {
                        in_degree[dep]--;
                    }
                    LOG_DEBUG("Skipping blocked/missing agent: %s", name.c_str());
                }
            }
        }

        if (ready.empty()) {
            if (!all_done()) {
                LOG_WARN("Blocked agents prevent completion: %zu/%zu done",
                         completed.size(), sequence.size());
            }
            break;
        }

        in_progress.insert(ready.begin(), ready.end());

        // Launch ready agents in parallel
        std::vector<std::jthread> threads;
        std::map<std::string, ModelMetrics> results;
        std::mutex results_mutex;

        for (const auto& name : ready) {
            threads.emplace_back([&, name]() {
                auto agent = getAgent(name);
                if (!agent || !running_) return;

                OrchestrationContext ctx;
                ctx.resources = current_resources_;
                ctx.metrics = current_metrics_;
                ctx.halt_requested = !running_;

                agent->execute(ctx);

                {
                    std::lock_guard<std::mutex> lock(results_mutex);
                    results[name] = ctx.metrics;
                }
            });
        }

        // Wait for all at this level (jthread joins on destruction)
        threads.clear();

        // Update state
        for (const auto& name : ready) {
            completed.insert(name);
            in_progress.erase(name);

            if (results.count(name)) {
                current_metrics_ = results[name];
            }
            for (const auto& dep : dependents[name]) {
                in_degree[dep]--;
            }
            notifyMetricCallbacks();
        }
    }

    workflow_graph_.resetExecutionState();
}

void Orchestrator::continuousMonitoringLoop(const WorkflowSpec& spec) {
    while (running_) {
        current_resources_ = memory_manager_->pollResources();
        evaluateConstraints();

        auto decision = decision_engine_.decide(current_resources_, current_metrics_);
        if (decision.confidence > 0.7) {
            auto plan = decision_engine_.buildPlan(decision, current_metrics_);
            applyOptimization(plan);
        }

        std::this_thread::sleep_for(
            std::chrono::milliseconds(static_cast<int>(spec.monitor_interval_ms)));
    }
}

} // namespace oraculo
