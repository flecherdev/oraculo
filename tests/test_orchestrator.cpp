#include <gtest/gtest.h>
#include "orchestrator/Orchestrator.hpp"
#include "orchestrator/DecisionEngine.hpp"
#include "orchestrator/WorkflowGraph.hpp"
#include "agents/MetricAgent.hpp"

using namespace oraculo;

TEST(OrchestratorTest, RegisterAndRunWorkflow) {
    auto mem_mgr = std::make_unique<MemoryManager>();
    Orchestrator orchestrator(std::move(mem_mgr));

    auto agent = std::make_shared<MetricAgent>();
    orchestrator.registerAgent(agent);

    WorkflowSpec spec;
    spec.agent_sequence = {"MetricAgent"};
    spec.continuous_monitoring = false;

    orchestrator.runWorkflow(spec);
    EXPECT_FALSE(orchestrator.isRunning());
}

TEST(OrchestratorTest, ProposeOptimizationWhenMemoryLow) {
    auto mem_mgr = std::make_unique<MemoryManager>();
    Orchestrator orchestrator(std::move(mem_mgr));

    ResourceSnapshot tight;
    tight.ram_total = 16ULL * 1024 * 1024 * 1024;
    tight.ram_available = 1ULL * 1024 * 1024 * 1024;
    tight.cpu_cores_available = 8;

    orchestrator.onResourceChange(tight);

    ModelMetrics metrics;
    metrics.model_size_bytes = 8ULL * 1024 * 1024 * 1024;
    orchestrator.onModelMetricsUpdate(metrics);

    auto plan = orchestrator.proposeOptimization();
    EXPECT_NE(plan.type, OptimizationType::None);
}

TEST(DecisionEngineTest, DetectsMemoryConstraint) {
    DecisionEngine engine;

    ResourceSnapshot snap;
    snap.ram_total = 16ULL * 1024 * 1024 * 1024;
    snap.ram_available = 1ULL * 1024 * 1024 * 1024;

    ModelMetrics metrics;
    auto decision = engine.decide(snap, metrics);

    EXPECT_NE(decision.action, OptimizationType::None);
}

TEST(DecisionEngineTest, NoDecisionWhenResourcesHealthy) {
    DecisionEngine engine;

    ResourceSnapshot snap;
    snap.ram_total = 16ULL * 1024 * 1024 * 1024;
    snap.ram_available = 14ULL * 1024 * 1024 * 1024;

    ModelMetrics metrics;
    auto decision = engine.decide(snap, metrics);

    EXPECT_EQ(decision.action, OptimizationType::None);
}

TEST(WorkflowGraphTest, ResolvesDependencies) {
    WorkflowGraph graph;
    graph.addNode({"LoadingAgent", {}, false, false});
    graph.addNode({"InferenceAgent", {"LoadingAgent"}, false, false});
    graph.addNode({"MetricAgent", {"InferenceAgent"}, false, false});

    auto order = graph.resolveExecutionOrder();
    ASSERT_EQ(order.size(), 3);

    auto load_pos = std::distance(order.begin(), std::find(order.begin(), order.end(), "LoadingAgent"));
    auto infer_pos = std::distance(order.begin(), std::find(order.begin(), order.end(), "InferenceAgent"));
    auto metric_pos = std::distance(order.begin(), std::find(order.begin(), order.end(), "MetricAgent"));

    EXPECT_LT(load_pos, infer_pos);
    EXPECT_LT(infer_pos, metric_pos);
}

TEST(OrchestratorTest, ParallelWorkflowCompletes) {
    auto mem_mgr = std::make_unique<MemoryManager>();
    Orchestrator orchestrator(std::move(mem_mgr));

    auto agent1 = std::make_shared<MetricAgent>();
    auto agent2 = std::make_shared<MetricAgent>();
    orchestrator.registerAgent(agent1);
    orchestrator.registerAgent(agent2);

    WorkflowSpec spec;
    spec.agent_sequence = {"MetricAgent", "MetricAgent"};
    spec.parallel_execution = true;
    spec.continuous_monitoring = false;

    orchestrator.runWorkflow(spec);
    EXPECT_FALSE(orchestrator.isRunning());
}

TEST(WorkflowGraphTest, DetectsCycle) {
    WorkflowGraph graph;
    graph.addNode({"A", {"B"}, false, false});
    graph.addNode({"B", {"C"}, false, false});
    graph.addNode({"C", {"A"}, false, false});

    EXPECT_TRUE(graph.hasCycle());
    EXPECT_FALSE(graph.isExecutable());
}
