#include "core/PluginAPI.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

/* ─── Plugin metadata ───────────────────────────────────────────────────── */

static oraculo_plugin_info_t info = {
    .api_version = ORACULO_PLUGIN_API_VERSION,
    .name = "quant-plugin",
    .description = "Example quantization plugin (Q4_K_M) — reduces RAM by ~75%",
    .version = "1.0.0",
    .optimization_type = 0,  /* QuantizationINT8 */
};

oraculo_plugin_info_t* oraculo_plugin_info(void) {
    return &info;
}

/* ─── Skill state ────────────────────────────────────────────────────────── */

typedef struct {
    int initialized;
    double last_ram_total;
    double last_ram_available;
    int execution_count;
} quant_state_t;

oraculo_skill_impl_t* oraculo_skill_create(void) {
    quant_state_t* state = (quant_state_t*)calloc(1, sizeof(quant_state_t));
    state->initialized = 1;
    state->execution_count = 0;
    return (oraculo_skill_impl_t*)state;
}

void oraculo_skill_destroy(oraculo_skill_impl_t* skill) {
    if (skill) {
        free(skill);
    }
}

void oraculo_skill_reset(oraculo_skill_impl_t* skill) {
    if (skill) {
        quant_state_t* state = (quant_state_t*)skill;
        state->execution_count = 0;
        state->last_ram_total = 0;
        state->last_ram_available = 0;
    }
}

/* ─── Execute ────────────────────────────────────────────────────────────── */

oraculo_skill_result_t oraculo_skill_execute(
    oraculo_skill_impl_t* skill,
    const oraculo_resources_t* resources)
{
    oraculo_skill_result_t result = {0};
    quant_state_t* state = (quant_state_t*)skill;

    if (!state || !state->initialized) {
        result.success = 0;
        snprintf(result.error_message, ORACULO_PLUGIN_MAX_ERROR,
                 "Plugin not initialized");
        return result;
    }

    state->execution_count++;
    state->last_ram_total = resources->ram_total;
    state->last_ram_available = resources->ram_available;

    /* Check if quantization would help: if RAM usage > 80%, apply */
    double ram_used_ratio = 1.0;
    if (resources->ram_total > 0) {
        ram_used_ratio = 1.0 - (resources->ram_available / resources->ram_total);
    }

    if (ram_used_ratio > 0.80) {
        /* Q4_K_M typically reduces model size by ~75% vs FP16 */
        result.success = 1;
        result.expected_memory_reduction_ratio = 0.75;
        result.expected_accuracy_impact = 0.02;   /* ~2% accuracy loss */
        result.expected_latency_impact = 0.0;      /* no latency change */
    } else if (ram_used_ratio > 0.60) {
        /* Moderate pressure: suggest FP16 — ~50% reduction */
        result.success = 1;
        result.expected_memory_reduction_ratio = 0.50;
        result.expected_accuracy_impact = 0.0;
        result.expected_latency_impact = 0.0;
    } else {
        /* RAM is fine — no optimization needed */
        result.success = 1;
        result.expected_memory_reduction_ratio = 0.0;
        result.expected_accuracy_impact = 0.0;
        result.expected_latency_impact = 0.0;
        snprintf(result.error_message, ORACULO_PLUGIN_MAX_ERROR,
                 "No optimization needed (RAM %.0f%% used)",
                 ram_used_ratio * 100.0);
        return result;
    }

    snprintf(result.error_message, ORACULO_PLUGIN_MAX_ERROR,
             "Quant plugin (exec #%d): RAM %.0f%% used → suggested reduction %.0f%%",
             state->execution_count,
             ram_used_ratio * 100.0,
             result.expected_memory_reduction_ratio * 100.0);

    return result;
}
