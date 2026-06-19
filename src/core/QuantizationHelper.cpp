#include "core/QuantizationHelper.hpp"
#include "core/Logger.hpp"
#include <cstring>
#include <sys/stat.h>

#ifdef ORACULO_LLAMA
#include <llama.h>
#endif

namespace oraculo {

int quant_ftype_from_name(const std::string& name) {
    if (name == "q4_0")    return 2;
    if (name == "q4_1")    return 3;
    if (name == "q8_0")    return 7;
    if (name == "q5_0")    return 8;
    if (name == "q5_1")    return 9;
    if (name == "q2_k")    return 10;
    if (name == "q3_k_s")  return 11;
    if (name == "q3_k_m")  return 12;
    if (name == "q3_k_l")  return 13;
    if (name == "q4_k_s")  return 14;
    if (name == "q4_k_m")  return 15;
    if (name == "q5_k_s")  return 16;
    if (name == "q5_k_m")  return 17;
    if (name == "q6_k")    return 18;
    if (name == "q2_k_s")  return 21;
    if (name == "q4_xs")   return 30;
    if (name == "fp16")    return 1;
    if (name == "fp32")    return 0;
    return 15; // default: Q4_K_M
}

std::string quant_output_path(const std::string& input_path, const std::string& quant_name) {
    auto dot = input_path.rfind('.');
    std::string base = (dot == std::string::npos) ? input_path : input_path.substr(0, dot);
    return base + "_" + quant_name + ".gguf";
}

QuantizationResult quantize_model(const std::string& input_path,
                                   const std::string& output_path,
                                   const std::string& quant_name,
                                   int n_threads)
{
    QuantizationResult result;

#ifdef ORACULO_LLAMA
    // Check input file exists
    struct stat st;
    if (stat(input_path.c_str(), &st) != 0) {
        result.error_msg = "Input file not found: " + input_path;
        LOG_ERROR("%s", result.error_msg.c_str());
        return result;
    }

    int ftype = quant_ftype_from_name(quant_name);

    LOG_INFO("Quantizing: %s -> %s (ftype=%d, %s)",
             input_path.c_str(), output_path.c_str(), ftype, quant_name.c_str());

    auto qparams = llama_model_quantize_default_params();
    qparams.ftype = static_cast<llama_ftype>(ftype);
    qparams.nthread = n_threads > 0 ? n_threads : 0; // 0 = auto
    qparams.allow_requantize = true;

    uint32_t ret = llama_model_quantize(input_path.c_str(), output_path.c_str(), &qparams);

    if (ret == 0) {
        result.success = true;
        result.output_path = output_path;

        // Get output file size
        if (stat(output_path.c_str(), &st) == 0) {
            result.output_size = static_cast<MemoryBytes>(st.st_size);
        }

        LOG_INFO("Quantization complete: %s (%.1f MB)",
                 output_path.c_str(),
                 result.output_size / (1024.0 * 1024.0));
    } else {
        result.error_msg = "llama_model_quantize failed with code " + std::to_string(ret);
        LOG_ERROR("%s", result.error_msg.c_str());
    }
#else
    (void)input_path;
    (void)output_path;
    (void)quant_name;
    (void)n_threads;
    result.error_msg = "Quantization not available (llama.cpp not compiled in)";
    LOG_WARN("%s", result.error_msg.c_str());
#endif

    return result;
}

} // namespace oraculo
