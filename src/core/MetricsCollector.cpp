#include "core/MetricsCollector.hpp"
#include "memory/HardwareMonitor.hpp"
#include "core/Logger.hpp"

namespace oraculo {

MetricsCollector::MetricsCollector()
    : start_time_(std::chrono::steady_clock::now())
{
}

void MetricsCollector::poll() {
    HardwareMonitor monitor;
    {
        std::lock_guard<std::mutex> lock(snap_mtx_);
        last_snap_ = monitor.sample();
    }
}

void MetricsCollector::trackRequest() {
    total_requests_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsCollector::trackInference() {
    total_inferences_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsCollector::trackToken(int count) {
    total_tokens_.fetch_add(static_cast<uint64_t>(count), std::memory_order_relaxed);
}

void MetricsCollector::trackOptimization(double memory_saved) {
    total_optimizations_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsCollector::trackCacheHit() {
    cache_hits_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsCollector::trackCacheMiss() {
    cache_misses_.fetch_add(1, std::memory_order_relaxed);
}

void MetricsCollector::trackDownload(size_t bytes) {
    total_downloaded_bytes_.fetch_add(bytes, std::memory_order_relaxed);
}

void MetricsCollector::setLoadedModels(int n) {
    loaded_models_.store(n, std::memory_order_relaxed);
}

void MetricsCollector::setCachedModels(int n) {
    cached_models_.store(n, std::memory_order_relaxed);
}

MetricSnapshot MetricsCollector::snapshot() const {
    MetricSnapshot s;

    {
        std::lock_guard<std::mutex> lock(snap_mtx_);
        s.ram_total = static_cast<double>(last_snap_.ram_total);
        s.ram_available = static_cast<double>(last_snap_.ram_available);
        s.ram_used_pct = last_snap_.ram_usage_ratio() * 100.0;
        s.vram_total = static_cast<double>(last_snap_.vram_total);
        s.vram_available = static_cast<double>(last_snap_.vram_available);
        s.cpu_util = static_cast<double>(last_snap_.cpu_utilization);
        s.gpu_util = static_cast<double>(last_snap_.gpu_utilization);
    }

    s.requests_total = total_requests_.load(std::memory_order_relaxed);
    s.inferences_total = total_inferences_.load(std::memory_order_relaxed);
    s.tokens_total = total_tokens_.load(std::memory_order_relaxed);
    s.optimizations_total = total_optimizations_.load(std::memory_order_relaxed);
    s.cache_hits = cache_hits_.load(std::memory_order_relaxed);
    s.cache_misses = cache_misses_.load(std::memory_order_relaxed);
    s.cached_models = static_cast<uint64_t>(cached_models_.load(std::memory_order_relaxed));
    s.downloaded_bytes = total_downloaded_bytes_.load(std::memory_order_relaxed);
    s.loaded_models = loaded_models_.load(std::memory_order_relaxed);

    auto now = std::chrono::steady_clock::now();
    s.uptime_sec = std::chrono::duration<double>(now - start_time_).count();

    return s;
}

void MetricsCollector::reset() {
    total_requests_.store(0, std::memory_order_relaxed);
    total_inferences_.store(0, std::memory_order_relaxed);
    total_tokens_.store(0, std::memory_order_relaxed);
    total_optimizations_.store(0, std::memory_order_relaxed);
    cache_hits_.store(0, std::memory_order_relaxed);
    cache_misses_.store(0, std::memory_order_relaxed);
    total_downloaded_bytes_.store(0, std::memory_order_relaxed);
}

std::string MetricsCollector::toPrometheus() const {
    auto s = snapshot();

    std::string out;
    out += "# HELP oraculo_uptime_seconds Server uptime\n";
    out += "# TYPE oraculo_uptime_seconds gauge\n";
    out += "oraculo_uptime_seconds " + std::to_string(s.uptime_sec) + "\n";

    out += "# HELP oraculo_ram_total_bytes Total system RAM\n";
    out += "# TYPE oraculo_ram_total_bytes gauge\n";
    out += "oraculo_ram_total_bytes " + std::to_string(s.ram_total) + "\n";

    out += "# HELP oraculo_ram_available_bytes Available system RAM\n";
    out += "# TYPE oraculo_ram_available_bytes gauge\n";
    out += "oraculo_ram_available_bytes " + std::to_string(s.ram_available) + "\n";

    out += "# HELP oraculo_ram_used_percent RAM usage percentage\n";
    out += "# TYPE oraculo_ram_used_percent gauge\n";
    out += "oraculo_ram_used_percent " + std::to_string(s.ram_used_pct) + "\n";

    if (s.vram_total > 0) {
        out += "# HELP oraculo_vram_total_bytes Total VRAM\n";
        out += "# TYPE oraculo_vram_total_bytes gauge\n";
        out += "oraculo_vram_total_bytes " + std::to_string(s.vram_total) + "\n";
        out += "# HELP oraculo_vram_available_bytes Available VRAM\n";
        out += "# TYPE oraculo_vram_available_bytes gauge\n";
        out += "oraculo_vram_available_bytes " + std::to_string(s.vram_available) + "\n";
    }

    out += "# HELP oraculo_cpu_utilization CPU utilization (0-1)\n";
    out += "# TYPE oraculo_cpu_utilization gauge\n";
    out += "oraculo_cpu_utilization " + std::to_string(s.cpu_util) + "\n";

    out += "# HELP oraculo_gpu_utilization GPU utilization (0-1)\n";
    out += "# TYPE oraculo_gpu_utilization gauge\n";
    out += "oraculo_gpu_utilization " + std::to_string(s.gpu_util) + "\n";

    out += "# HELP oraculo_requests_total Total HTTP requests handled\n";
    out += "# TYPE oraculo_requests_total counter\n";
    out += "oraculo_requests_total " + std::to_string(s.requests_total) + "\n";

    out += "# HELP oraculo_inferences_total Total inference calls\n";
    out += "# TYPE oraculo_inferences_total counter\n";
    out += "oraculo_inferences_total " + std::to_string(s.inferences_total) + "\n";

    out += "# HELP oraculo_tokens_total Total tokens generated\n";
    out += "# TYPE oraculo_tokens_total counter\n";
    out += "oraculo_tokens_total " + std::to_string(s.tokens_total) + "\n";

    out += "# HELP oraculo_optimizations_total Total optimizations applied\n";
    out += "# TYPE oraculo_optimizations_total counter\n";
    out += "oraculo_optimizations_total " + std::to_string(s.optimizations_total) + "\n";

    out += "# HELP oraculo_cache_hits_total Cache hits\n";
    out += "# TYPE oraculo_cache_hits_total counter\n";
    out += "oraculo_cache_hits_total " + std::to_string(s.cache_hits) + "\n";

    out += "# HELP oraculo_cache_misses_total Cache misses\n";
    out += "# TYPE oraculo_cache_misses_total counter\n";
    out += "oraculo_cache_misses_total " + std::to_string(s.cache_misses) + "\n";

    out += "# HELP oraculo_cached_models Number of models in cache\n";
    out += "# TYPE oraculo_cached_models gauge\n";
    out += "oraculo_cached_models " + std::to_string(s.cached_models) + "\n";

    out += "# HELP oraculo_downloaded_bytes_total Total bytes downloaded\n";
    out += "# TYPE oraculo_downloaded_bytes_total counter\n";
    out += "oraculo_downloaded_bytes_total " + std::to_string(s.downloaded_bytes) + "\n";

    out += "# HELP oraculo_loaded_models Number of loaded models\n";
    out += "# TYPE oraculo_loaded_models gauge\n";
    out += "oraculo_loaded_models " + std::to_string(s.loaded_models) + "\n";

    return out;
}

std::string MetricsCollector::toJSON() const {
    auto s = snapshot();

    std::string out = "{\n";
    out += "  \"uptime_sec\": " + std::to_string(s.uptime_sec) + ",\n";
    out += "  \"ram\": {\n";
    out += "    \"total_bytes\": " + std::to_string(s.ram_total) + ",\n";
    out += "    \"available_bytes\": " + std::to_string(s.ram_available) + ",\n";
    out += "    \"used_percent\": " + std::to_string(s.ram_used_pct) + "\n";
    out += "  },\n";
    out += "  \"cpu_utilization\": " + std::to_string(s.cpu_util) + ",\n";
    out += "  \"gpu_utilization\": " + std::to_string(s.gpu_util) + ",\n";
    out += "  \"requests_total\": " + std::to_string(s.requests_total) + ",\n";
    out += "  \"inferences_total\": " + std::to_string(s.inferences_total) + ",\n";
    out += "  \"tokens_total\": " + std::to_string(s.tokens_total) + ",\n";
    out += "  \"optimizations_total\": " + std::to_string(s.optimizations_total) + ",\n";
    out += "  \"cache_hits\": " + std::to_string(s.cache_hits) + ",\n";
    out += "  \"cache_misses\": " + std::to_string(s.cache_misses) + ",\n";
    out += "  \"cached_models\": " + std::to_string(s.cached_models) + ",\n";
    out += "  \"downloaded_bytes\": " + std::to_string(s.downloaded_bytes) + ",\n";
    out += "  \"loaded_models\": " + std::to_string(s.loaded_models) + "\n";
    out += "}\n";

    return out;
}

} // namespace oraculo
