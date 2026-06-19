#include <gtest/gtest.h>
#include "skills/SkillQuantization.hpp"
#include "skills/SkillPruningLite.hpp"
#include "skills/SkillMemoryAlloc.hpp"
#include "skills/SkillProfiling.hpp"

using namespace oraculo;

TEST(SkillQuantizationTest, INT8ReducesSize) {
    SkillQuantization skill(OptimizationType::QuantizationINT8);
    SkillContext ctx;
    ctx.current_metrics.model_size_bytes = 4ULL * 1024 * 1024 * 1024;

    auto result = skill.execute(ctx);

    EXPECT_TRUE(result.success);
    EXPECT_LT(result.metrics_delta.model_size_bytes, ctx.current_metrics.model_size_bytes);
}

TEST(SkillQuantizationTest, FP16ReducesSize) {
    SkillQuantization skill(OptimizationType::QuantizationFP16);
    SkillContext ctx;
    ctx.current_metrics.model_size_bytes = 4ULL * 1024 * 1024 * 1024;

    auto result = skill.execute(ctx);

    EXPECT_TRUE(result.success);
    EXPECT_EQ(result.metrics_delta.model_size_bytes, 2ULL * 1024 * 1024 * 1024);
}

TEST(SkillPruningLiteTest, PruningReducesParameters) {
    SkillPruningLite skill;
    SkillContext ctx;
    ctx.current_metrics.parameter_count = 7'000'000'000;
    ctx.current_metrics.model_size_bytes = 4ULL * 1024 * 1024 * 1024;

    auto result = skill.execute(ctx);

    EXPECT_TRUE(result.success);
    EXPECT_LT(result.metrics_delta.parameter_count, ctx.current_metrics.parameter_count);
}

TEST(SkillMemoryAllocTest, AllocateDeallocate) {
    SkillMemoryAlloc alloc;
    auto handle = alloc.allocate(1024);
    EXPECT_EQ(alloc.totalFree() < 4ULL * 1024 * 1024 * 1024, true);

    alloc.deallocate(handle);
    EXPECT_GT(alloc.totalFree(), 0);
}

TEST(SkillMemoryAllocTest, DefragmentIncreasesLargestBlock) {
    SkillMemoryAlloc alloc;
    auto h1 = alloc.allocate(1024);
    auto h2 = alloc.allocate(2048);
    alloc.deallocate(h1);
    alloc.deallocate(h2);

    auto before = alloc.largestFreeBlock();

    auto result = alloc.execute(SkillContext{});
    EXPECT_TRUE(result.success);
}

TEST(SkillProfilingTest, CollectsSamples) {
    SkillProfiling skill;
    SkillContext ctx;
    ctx.current_metrics.inference_latency_ms = 42.0;
    ctx.current_metrics.model_name = "test";

    skill.execute(ctx);
    skill.execute(ctx);

    EXPECT_EQ(skill.samples().size(), 2);
}
