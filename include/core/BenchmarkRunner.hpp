#pragma once

#include <string>
#include <vector>
#include "core/Types.hpp"
#include "core/ModelBackend.hpp"
#include "skills/SkillProfiling.hpp"

namespace oraculo {

struct BenchmarkLayerResult {
    uint32_t layer_index{0};
    std::string layer_name;
    double latency_ms{0.0};
    MemoryBytes memory_bytes{0};
    double param_ratio{0.0}; // fraction of total params
};

struct BenchmarkReport {
    std::string model_path;
    std::string architecture;
    uint64_t parameter_count{0};
    uint64_t block_count{0};
    MemoryBytes file_size{0};
    std::string precision;
    double total_latency_ms{0.0};
    double avg_latency_ms{0.0};
    int num_iterations{0};
    std::vector<BenchmarkLayerResult> layers;
    std::vector<ProfileSample> profile_samples;

    std::string toCSV() const;
    void printSummary() const;
};

class BenchmarkRunner {
public:
    BenchmarkRunner(const std::string& model_path, int iterations = 3);

    bool run();
    const BenchmarkReport& report() const { return report_; }

private:
    std::string model_path_;
    int iterations_;
    BenchmarkReport report_;

    void estimateLayerBreakdown(const GGUFFile& info);
};

} // namespace oraculo
