#ifndef RIFE_MAGMA_C_API_H
#define RIFE_MAGMA_C_API_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define RIFE_API __attribute__((visibility("default")))

typedef struct RifeHandle RifeHandle;

RIFE_API int rife_get_gpu_count(void);
RIFE_API RifeHandle* rife_create(
    const char* model_dir,
    int gpu_id,
    int num_threads,
    int padding,
    int uhd_mode
);
RIFE_API int rife_process_rgb(
    RifeHandle* handle,
    const uint8_t* in0_rgb,
    const uint8_t* in1_rgb,
    int width,
    int height,
    float timestep,
    uint8_t* out_rgb
);
RIFE_API int rife_process_flow(
    RifeHandle* handle,
    const uint8_t* in0_rgb,
    const uint8_t* in1_rgb,
    int width,
    int height,
    float timestep,
    uint16_t* out_flow_rgba16f,
    uint8_t* out_mask_u8
);
RIFE_API void rife_destroy(RifeHandle* handle);

#ifdef __cplusplus
}
#endif

#endif // RIFE_MAGMA_C_API_H
