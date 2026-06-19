#pragma once

#include <string>
#include <cstdint>
#include "Types.hpp"

namespace oraculo {

struct QuantizationResult {
    bool success{false};
    std::string output_path;
    MemoryBytes output_size{0};
    std::string error_msg;
};

// Returns the llama.cpp ftype enum value for a given quantization name.
// Names: q4_0, q4_k_m, q5_k_m, q8_0, q2_k, q3_k_m, q6_k, fp16, fp32, etc.
int quant_ftype_from_name(const std::string& name);

// Generate output path: "/path/to/model_q4_k_m.gguf"
std::string quant_output_path(const std::string& input_path, const std::string& quant_name);

// Quantize a GGUF model file. Only available when ORACULO_LLAMA is defined.
// Falls back to stub (returns false) when llama.cpp is not compiled in.
QuantizationResult quantize_model(const std::string& input_path,
                                   const std::string& output_path,
                                   const std::string& quant_name,
                                   int n_threads = 0);

} // namespace oraculo
