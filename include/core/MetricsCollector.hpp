#pragma once

#include <string>
#include <atomic>
#include <mutex>
#include <vector>
#include <chrono>
#include "core/Types.hpp"

namespace oraculo {

struct MetricSnapshot {
    double ram_total{0};
    double ram_available{0};
    double ram_used_pct{0};
    double vram_total{0};
    double vram_available{0};
    double cpu_util{0};
    double gpu_util{0};
    uint64_t requests_total{0};
    uint64_t inferences_total{0};
    uint64_t tokens_total{0};
    uint64_t optimizations_total{0};
    uint64_t cache_hits{0};
    uint64_t cache_misses{0};
    uint64_t cached_models{0};
    uint64_t downloaded_bytes{0};
    double uptime_sec{0};
    int loaded_models{0};
};

class MetricsCollector {
public:
    MetricsCollector();

    void poll();
    void trackRequest();
    void trackInference();
    void trackToken(int count);
    void trackOptimization(double memory_saved);
    void trackCacheHit();
    void trackCacheMiss();
    void trackDownload(size_t bytes);
    void setLoadedModels(int n);
    void setCachedModels(int n);

    MetricSnapshot snapshot() const;
    std::string toPrometheus() const;
    std::string toJSON() const;
    void reset();

private:
    ResourceSnapshot last_snap_;
    std::chrono::steady_clock::time_point start_time_;

    std::atomic<uint64_t> total_requests_{0};
    std::atomic<uint64_t> total_inferences_{0};
    std::atomic<uint64_t> total_tokens_{0};
    std::atomic<uint64_t> total_optimizations_{0};
    std::atomic<uint64_t> cache_hits_{0};
    std::atomic<uint64_t> cache_misses_{0};
    std::atomic<uint64_t> total_downloaded_bytes_{0};
    std::atomic<int> loaded_models_{0};
    std::atomic<int> cached_models_{0};

    mutable std::mutex snap_mtx_;
};

} // namespace oraculo
