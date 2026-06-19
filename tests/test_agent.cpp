#include <gtest/gtest.h>
#include "agents/MetricAgent.hpp"
#include "agents/InferenceAgent.hpp"
#include "agents/OptimizationAgent.hpp"
#include "agents/LoadingAgent.hpp"

using namespace oraculo;

TEST(MetricAgentTest, ExecuteReturnsMetrics) {
    MetricAgent agent;
    OrchestrationContext ctx;
    ctx.resources.ram_total = 16ULL * 1024 * 1024 * 1024;
    ctx.resources.ram_available = 8ULL * 1024 * 1024 * 1024;

    agent.execute(ctx);

    EXPECT_EQ(agent.status(), AgentStatus::Completed);
}

TEST(InferenceAgentTest, ExecuteCompletes) {
    InferenceAgent agent;
    OrchestrationContext ctx;

    agent.execute(ctx);

    EXPECT_EQ(agent.status(), AgentStatus::Completed);
}

TEST(InferenceAgentTest, EvaluateFitWithLowCores) {
    InferenceAgent agent;
    ResourceSnapshot snap;
    snap.cpu_cores_available = 1;
    snap.ram_total = 16ULL * 1024 * 1024 * 1024;
    snap.ram_available = 8ULL * 1024 * 1024 * 1024;

    auto score = agent.evaluateResourceFit(snap);
    EXPECT_LT(score, 1.0);
}

TEST(LoadingAgentTest, ModelPath) {
    LoadingAgent agent;
    agent.setModelPath("/models/test.gguf");
    EXPECT_FALSE(agent.isModelLoaded());
}

TEST(LoadingAgentTest, ModelIdFailsGracefullyOnBadDownload) {
    LoadingAgent agent;
    agent.setModelId("nonexistent-org-12345/model", "file.gguf");
    OrchestrationContext ctx;
    agent.execute(ctx);
    EXPECT_EQ(agent.status(), AgentStatus::Failed);
}

TEST(OptimizationAgentTest, ProposePlanReturnsCandidate) {
    OptimizationAgent agent;
    ModelMetrics metrics;
    metrics.model_size_bytes = 4ULL * 1024 * 1024 * 1024;
    metrics.parameter_count = 7'000'000'000;

    ResourceSnapshot resources;
    resources.ram_total = 16ULL * 1024 * 1024 * 1024;
    resources.ram_available = 2ULL * 1024 * 1024 * 1024;

    auto plan = agent.proposePlan(metrics, resources);
    EXPECT_NE(plan.type, OptimizationType::None);
}
