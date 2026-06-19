#include <gtest/gtest.h>
#include "core/MetricsCollector.hpp"
#include "core/Logger.hpp"

using namespace oraculo;

TEST(MetricsTest, DefaultValues) {
    MetricsCollector mc;
    auto s = mc.snapshot();
    EXPECT_EQ(s.requests_total, 0);
    EXPECT_EQ(s.inferences_total, 0);
    EXPECT_EQ(s.tokens_total, 0);
    EXPECT_EQ(s.optimizations_total, 0);
    EXPECT_EQ(s.cache_hits, 0);
    EXPECT_EQ(s.cache_misses, 0);
    EXPECT_EQ(s.cached_models, 0);
    EXPECT_EQ(s.loaded_models, 0);
}

TEST(MetricsTest, TrackRequests) {
    MetricsCollector mc;
    mc.trackRequest();
    mc.trackRequest();
    mc.trackRequest();
    EXPECT_EQ(mc.snapshot().requests_total, 3);
}

TEST(MetricsTest, TrackInferences) {
    MetricsCollector mc;
    mc.trackInference();
    EXPECT_EQ(mc.snapshot().inferences_total, 1);
    mc.trackInference();
    EXPECT_EQ(mc.snapshot().inferences_total, 2);
}

TEST(MetricsTest, TrackTokens) {
    MetricsCollector mc;
    mc.trackToken(100);
    mc.trackToken(50);
    EXPECT_EQ(mc.snapshot().tokens_total, 150);
}

TEST(MetricsTest, TrackOptimization) {
    MetricsCollector mc;
    mc.trackOptimization(0.75);
    EXPECT_EQ(mc.snapshot().optimizations_total, 1);
}

TEST(MetricsTest, TrackCache) {
    MetricsCollector mc;
    mc.trackCacheHit();
    mc.trackCacheHit();
    mc.trackCacheMiss();
    EXPECT_EQ(mc.snapshot().cache_hits, 2);
    EXPECT_EQ(mc.snapshot().cache_misses, 1);
}

TEST(MetricsTest, TrackDownload) {
    MetricsCollector mc;
    mc.trackDownload(1024);
    EXPECT_EQ(mc.snapshot().downloaded_bytes, 1024);
}

TEST(MetricsTest, SetModelCounts) {
    MetricsCollector mc;
    mc.setLoadedModels(2);
    mc.setCachedModels(5);
    EXPECT_EQ(mc.snapshot().loaded_models, 2);
    EXPECT_EQ(mc.snapshot().cached_models, 5);
}

TEST(MetricsTest, ResetClearsCounters) {
    MetricsCollector mc;
    mc.trackRequest();
    mc.trackInference();
    mc.trackToken(50);
    mc.reset();
    EXPECT_EQ(mc.snapshot().requests_total, 0);
    EXPECT_EQ(mc.snapshot().inferences_total, 0);
    EXPECT_EQ(mc.snapshot().tokens_total, 0);
}

TEST(MetricsTest, PrometheusOutput) {
    MetricsCollector mc;
    mc.trackRequest();
    mc.trackToken(42);
    std::string prom = mc.toPrometheus();
    EXPECT_NE(prom.find("oraculo_requests_total 1"), std::string::npos);
    EXPECT_NE(prom.find("oraculo_tokens_total 42"), std::string::npos);
    EXPECT_NE(prom.find("# HELP"), std::string::npos);
    EXPECT_NE(prom.find("# TYPE"), std::string::npos);
}

TEST(MetricsTest, JSONOutput) {
    MetricsCollector mc;
    mc.setLoadedModels(1);
    mc.trackInference();
    std::string json = mc.toJSON();
    EXPECT_NE(json.find("\"loaded_models\": 1"), std::string::npos);
    EXPECT_NE(json.find("\"inferences_total\": 1"), std::string::npos);
}

TEST(MetricsTest, PollDoesNotCrash) {
    MetricsCollector mc;
    EXPECT_NO_THROW(mc.poll());
    auto s = mc.snapshot();
    EXPECT_GT(s.ram_total, 0);
}

TEST(MetricsTest, LoggerJSONFormat) {
    auto& log = Logger::instance();
    log.set_format(LogFormat::JSON);
    EXPECT_EQ(log.format(), LogFormat::JSON);

    // Just verify it doesn't crash
    LOG_INFO("test json log");
    LOG_WARN("test warning with value %d", 42);

    log.set_format(LogFormat::TEXT);
    EXPECT_EQ(log.format(), LogFormat::TEXT);
}
