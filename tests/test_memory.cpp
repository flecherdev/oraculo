#include <gtest/gtest.h>
#include "memory/MemoryManager.hpp"
#include "memory/HardwareMonitor.hpp"
#include "memory/ModelSpecs.hpp"
#include "memory/ResourceLimits.hpp"

using namespace oraculo;

TEST(MemoryManagerTest, PollResourcesReturnsSnapshot) {
    MemoryManager mm;
    auto snap = mm.pollResources();

    EXPECT_GT(snap.ram_total, 0);
    EXPECT_GT(snap.cpu_cores_available, 0);
}

TEST(MemoryManagerTest, CanFitModel) {
    MemoryManager mm;
    ModelMetrics metrics;
    metrics.model_size_bytes = 1ULL * 1024 * 1024 * 1024;

    EXPECT_TRUE(mm.canFitModel(metrics));
}

TEST(MemoryManagerTest, CannotFitHugeModel) {
    MemoryManager mm;
    ModelMetrics metrics;
    metrics.model_size_bytes = 1ULL << 50; // 1 PB

    EXPECT_FALSE(mm.canFitModel(metrics));
}

TEST(MemoryManagerTest, AllocateDeallocate) {
    MemoryManager mm;
    auto handle = mm.allocate(1024, DeviceType::CPU, "test");
    EXPECT_GT(handle, 0);
    EXPECT_EQ(mm.allocationCount(), 1);

    mm.deallocate(handle);
    EXPECT_EQ(mm.allocationCount(), 0);
}

TEST(MemoryManagerTest, SuggestMemoryOptimizationReturnsPlan) {
    MemoryManager mm;
    ModelMetrics metrics;
    metrics.model_size_bytes = 4ULL * 1024 * 1024 * 1024;

    auto plan = mm.suggestMemoryOptimization(metrics);
    EXPECT_NO_THROW(plan.type);
}

TEST(HardwareMonitorTest, EnumeratesCPU) {
    HardwareMonitor monitor;
    auto devices = monitor.enumerateDevices();
    ASSERT_GT(devices.size(), 0);
    EXPECT_EQ(devices[0].type, DeviceType::CPU);
}

TEST(ModelSpecsTest, SizeInPrecision) {
    ModelSpecs specs;
    specs.total_size = 4ULL * 1024 * 1024 * 1024;

    EXPECT_EQ(specs.sizeInPrecision("INT8"), 1ULL * 1024 * 1024 * 1024);
    EXPECT_EQ(specs.sizeInPrecision("FP16"), 2ULL * 1024 * 1024 * 1024);
    EXPECT_EQ(specs.sizeInPrecision("FP32"), 4ULL * 1024 * 1024 * 1024);
}

TEST(ResourceLimitsTest, DetectReturnsDefaults) {
    auto limits = ResourceLimits::detect();
    EXPECT_GT(limits.max_ram_usage, 0);
    EXPECT_GT(limits.min_cpu_cores, 0);
}

TEST(ResourceLimitsTest, EffectiveMaxRespectsMargin) {
    ResourceLimits limits;
    limits.max_ram_usage = 16ULL * 1024 * 1024 * 1024;
    limits.safety_margin = 256 * 1024 * 1024;

    auto effective = limits.effectiveMaxRAM();
    EXPECT_EQ(effective, limits.max_ram_usage - limits.safety_margin);
}
