#pragma once

#include <string>
#include <vector>
#include "core/Types.hpp"

namespace oraculo {

struct LayerSpec {
    std::string name;
    ModelLayerIndex index{0};
    MemoryBytes weights_size{0};
    MemoryBytes activation_size{0};
    ComputeUnits flops{0.0f};
    std::string precision{"FP32"};
    bool offloadable{true};
};

struct ModelSpecs {
    std::string name;
    std::string version;
    std::string format;
    MemoryBytes total_size{0};
    size_t parameter_count{0};
    size_t layer_count{0};
    MemoryBytes inference_memory_peak{0};
    ComputeUnits total_flops{0.0f};
    std::vector<LayerSpec> layers;

    MemoryBytes sizeInPrecision(const std::string& target_precision) const;
    bool isCompatibleWith(const ResourceSnapshot& resources) const;
    std::vector<LayerSpec> layersAboveThreshold(MemoryBytes threshold) const;
};

} // namespace oraculo
