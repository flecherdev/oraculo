#ifndef ORACULO_PLUGIN_API_H
#define ORACULO_PLUGIN_API_H

#ifdef __cplusplus
extern "C" {
#endif

#define ORACULO_PLUGIN_API_VERSION 1
#define ORACULO_PLUGIN_MAX_ERROR 256

typedef struct oraculo_skill_impl oraculo_skill_impl_t;

typedef struct {
    double ram_total;
    double ram_available;
    double vram_total;
    double vram_available;
    double cpu_utilization;
    double gpu_utilization;
} oraculo_resources_t;

typedef struct {
    int success;
    char error_message[ORACULO_PLUGIN_MAX_ERROR];
    double expected_memory_reduction_ratio;
    double expected_accuracy_impact;
    double expected_latency_impact;
} oraculo_skill_result_t;

typedef struct {
    int api_version;
    const char* name;
    const char* description;
    const char* version;
    int optimization_type;
} oraculo_plugin_info_t;

// Required exports — every plugin must implement these
oraculo_plugin_info_t* oraculo_plugin_info(void);
oraculo_skill_impl_t* oraculo_skill_create(void);
void oraculo_skill_destroy(oraculo_skill_impl_t* skill);
oraculo_skill_result_t oraculo_skill_execute(oraculo_skill_impl_t* skill,
                                               const oraculo_resources_t* resources);
void oraculo_skill_reset(oraculo_skill_impl_t* skill);

#ifdef __cplusplus
}
#endif

#endif
