#include "memory/ModelSpecs.hpp"
#include <algorithm>

namespace oraculo {

MemoryBytes ModelSpecs::sizeInPrecision(const std::string& target_precision) const {
    static constexpr double fp32_bytes = 4.0;
    static constexpr double fp16_bytes = 2.0;
    static constexpr double int8_bytes = 1.0;

    double ratio = 1.0;
    if (target_precision == "FP16" || target_precision == "BF16") ratio = fp16_bytes / fp32_bytes;
    else if (target_precision == "INT8") ratio = int8_bytes / fp32_bytes;

    return static_cast<MemoryBytes>(static_cast<double>(total_size) * ratio);
}

bool ModelSpecs::isCompatibleWith(const ResourceSnapshot& resources) const {
    if (inference_memory_peak > resources.ram_available) return false;
    if (resources.vram_total > 0 && inference_memory_peak > resources.vram_available) return false;
    return true;
}

std::vector<LayerSpec> ModelSpecs::layersAboveThreshold(MemoryBytes threshold) const {
    std::vector<LayerSpec> result;
    for (const auto& layer : layers) {
        if (layer.weights_size > threshold) {
            result.push_back(layer);
        }
    }
    return result;
}

} // namespace oraculo
