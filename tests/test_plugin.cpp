#include <gtest/gtest.h>
#include <cstdio>
#include <cstdlib>
#include "core/PluginSystem.hpp"

using namespace oraculo;

// ─── PluginManager defaults ─────────────────────────────────────────────────

TEST(PluginTest, DefaultPluginDir) {
    PluginManager pm;
    std::string dir = pm.defaultPluginDir();
    EXPECT_NE(dir, "");
    EXPECT_TRUE(dir.find(".cache/oraculo/plugins") != std::string::npos);
}

TEST(PluginTest, NoPluginsInitially) {
    PluginManager pm;
    auto names = pm.listPlugins();
    EXPECT_TRUE(names.empty());
}

TEST(PluginTest, HasPluginReturnsFalseForMissing) {
    PluginManager pm;
    EXPECT_FALSE(pm.hasPlugin("nonexistent"));
}

TEST(PluginTest, ScanEmptyDir) {
    PluginManager pm;
    // Create a temp empty dir
    char tmp[] = "/tmp/oraculo_plugin_test_XXXXXX";
    char* d = mkdtemp(tmp);
    ASSERT_TRUE(d != nullptr);

    auto found = pm.searchPluginDir(d);
    EXPECT_TRUE(found.empty());

    std::remove(d);
}

TEST(PluginTest, CreateSkillFromMissingPlugin) {
    PluginManager pm;
    auto skill = pm.createSkill("nonexistent");
    EXPECT_EQ(skill, nullptr);
}

// ─── Helpers ─────────────────────────────────────────────────────────────────

static std::string pluginPath() {
    return std::string(ORACULO_TEST_PLUGIN_DIR) + "/liboraculo_example_quant_plugin.dylib";
}

// ─── Plugin lifecycle ───────────────────────────────────────────────────────

TEST(PluginTest, LoadExamplePlugin) {
    std::string plugin_path = pluginPath();

    PluginManager pm;
    EXPECT_TRUE(pm.loadPlugin(plugin_path));
    EXPECT_TRUE(pm.hasPlugin("quant-plugin"));

    auto names = pm.listPlugins();
    EXPECT_EQ(names.size(), 1);
    EXPECT_TRUE(names[0].find("quant-plugin") != std::string::npos);
}

TEST(PluginTest, CreateSkillFromPlugin) {
    PluginManager pm;
    ASSERT_TRUE(pm.loadPlugin(pluginPath()));

    auto skill = pm.createSkill("quant-plugin");
    ASSERT_NE(skill, nullptr);
    EXPECT_EQ(skill->name(), "quant-plugin");
    EXPECT_EQ(skill->optimizationType(), OptimizationType::QuantizationINT8);
}

TEST(PluginTest, PluginSkillExecute) {
    PluginManager pm;
    ASSERT_TRUE(pm.loadPlugin(pluginPath()));

    auto skill = pm.createSkill("quant-plugin");
    ASSERT_NE(skill, nullptr);

    // Create a context with high RAM pressure
    SkillContext ctx;
    ctx.current_resources.ram_total = 8589934592;   // 8 GB
    ctx.current_resources.ram_available = 858993459; // ~10% free → high pressure
    ctx.current_metrics.model_size_bytes = 1ULL * 1024 * 1024 * 1024; // 1 GB model
    ctx.current_metrics.parameter_count = 3'000'000'000;

    auto result = skill->execute(ctx);
    EXPECT_TRUE(result.success);
    // High pressure → should suggest reduction > 0
    EXPECT_GT(result.metrics_delta.model_size_bytes, 0);
    EXPECT_LT(result.metrics_delta.model_size_bytes, ctx.current_metrics.model_size_bytes);
}

TEST(PluginTest, PluginSkillLowPressure) {
    PluginManager pm;
    ASSERT_TRUE(pm.loadPlugin(pluginPath()));

    auto skill = pm.createSkill("quant-plugin");
    ASSERT_NE(skill, nullptr);

    // Low RAM pressure
    SkillContext ctx;
    ctx.current_resources.ram_total = 8589934592;
    ctx.current_resources.ram_available = 6012954214ull; // ~70% free → low pressure
    ctx.current_metrics.model_size_bytes = 1ULL * 1024 * 1024 * 1024;

    auto result = skill->execute(ctx);
    EXPECT_TRUE(result.success);
    // Low pressure → no reduction suggested (metrics_delta stays 0 = no change)
    EXPECT_EQ(result.metrics_delta.model_size_bytes, 0ull);
}

TEST(PluginTest, UnloadPlugin) {
    PluginManager pm;
    ASSERT_TRUE(pm.loadPlugin(pluginPath()));
    EXPECT_TRUE(pm.hasPlugin("quant-plugin"));

    EXPECT_TRUE(pm.unloadPlugin("quant-plugin"));
    EXPECT_FALSE(pm.hasPlugin("quant-plugin"));
}

TEST(PluginTest, HotReloadPlugin) {
    PluginManager pm;
    ASSERT_TRUE(pm.loadPlugin(pluginPath()));
    EXPECT_TRUE(pm.hasPlugin("quant-plugin"));

    EXPECT_TRUE(pm.hotReload("quant-plugin"));
    EXPECT_TRUE(pm.hasPlugin("quant-plugin"));

    // Should still be functional after reload
    auto skill = pm.createSkill("quant-plugin");
    ASSERT_NE(skill, nullptr);
    EXPECT_EQ(skill->name(), "quant-plugin");
}

TEST(PluginTest, CantLoadTwice) {
    PluginManager pm;
    EXPECT_TRUE(pm.loadPlugin(pluginPath()));
    // Second load of same path should succeed (already loaded)
    EXPECT_TRUE(pm.loadPlugin(pluginPath())); // idempotent
    EXPECT_EQ(pm.listPlugins().size(), 1);
}

TEST(PluginTest, LoadFailsForBadPath) {
    PluginManager pm;
    EXPECT_FALSE(pm.loadPlugin("/nonexistent/plugin.dylib"));
}
