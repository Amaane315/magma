#include "rife_c_api.h"
#include "rife.h"
#include "gpu.h"

#include <android/log.h>
#include <malloc.h>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>

#define RLOGI(...) __android_log_print(ANDROID_LOG_INFO, "MagmaRIFE", __VA_ARGS__)
#define RLOGE(...) __android_log_print(ANDROID_LOG_ERROR, "MagmaRIFE", __VA_ARGS__)

namespace {
std::once_flag g_gpu_init_once;
int g_gpu_count_cached = 0;

void ensure_gpu_instance_once() {
    std::call_once(g_gpu_init_once, []() {
        // Initialize ncnn + glslang ONCE per process lifetime.
        // Never call destroy_gpu_instance() mid-process (glslang Finalize->Reinit SIGSEGV).
        ncnn::create_gpu_instance();
        g_gpu_count_cached = ncnn::get_gpu_count();
        RLOGI("ncnn Vulkan GPU instance ready (count=%d)", g_gpu_count_cached);
    });
}

bool file_readable(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fclose(fp);
    return true;
}
} // namespace

struct RifeHandle {
    RIFE* rife;
    std::mutex proc_mutex;
};

int rife_get_gpu_count(void) {
    ensure_gpu_instance_once();
    return g_gpu_count_cached;
}

RifeHandle* rife_create(
    const char* model_dir,
    int gpu_id,
    int num_threads,
    int padding,
    int uhd_mode
) {
    if (!model_dir || model_dir[0] == '\0') {
        RLOGE("rife_create: empty model_dir");
        return nullptr;
    }

    std::string dir(model_dir);
    if (!file_readable(dir + "/flownet.param") || !file_readable(dir + "/flownet.bin")) {
        RLOGE("rife_create: missing flownet.param/bin in %s", dir.c_str());
        return nullptr;
    }

    int eff_gpu = -1;
    if (gpu_id >= 0) {
        ensure_gpu_instance_once();
        if (g_gpu_count_cached > 0) {
            eff_gpu = (gpu_id < g_gpu_count_cached) ? gpu_id : ncnn::get_default_gpu_index();
            if (eff_gpu < 0 || eff_gpu >= g_gpu_count_cached) eff_gpu = 0;
        }
    }

    // Strictly cap Vulkan to 1 worker thread to prevent mobile VRAM spikes/OOM
    int eff_threads = (eff_gpu >= 0) ? 1 : (num_threads > 0 ? num_threads : 2);
    int eff_padding = (padding >= 32 && (padding & (padding - 1)) == 0) ? padding : 64;

    RIFE* rife = new (std::nothrow) RIFE(
        eff_gpu,
        false,              // tta_mode
        false,              // tta_temporal_mode
        uhd_mode != 0,      // uhd_mode
        eff_threads,        // num_threads
        false,              // rife_v2
        true,               // rife_v4 (both v4.25-lite and v4.25-heavy)
        eff_padding         // 128 for lite, 64 for heavy
    );
    if (!rife) {
        RLOGE("rife_create: OOM allocating RIFE");
        return nullptr;
    }

    int rc = rife->load(dir);
    if (rc != 0) {
        RLOGE("rife_create: rife->load(%s) failed rc=%d", dir.c_str(), rc);
        delete rife;
        return nullptr;
    }

    RifeHandle* h = new (std::nothrow) RifeHandle();
    if (!h) {
        delete rife;
        return nullptr;
    }
    h->rife = rife;
    RLOGI("rife_create OK: dir=%s gpu=%d pad=%d", dir.c_str(), eff_gpu, eff_padding);
    return h;
}

int rife_process_rgb(
    RifeHandle* handle,
    const uint8_t* in0_rgb,
    const uint8_t* in1_rgb,
    int width,
    int height,
    float timestep,
    uint8_t* out_rgb
) {
    if (!handle || !handle->rife || !in0_rgb || !in1_rgb || !out_rgb || width <= 0 || height <= 0) {
        return -1;
    }

    const size_t nbytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3u;
    if (timestep <= 0.001f) {
        std::memcpy(out_rgb, in0_rgb, nbytes);
        return 0;
    }
    if (timestep >= 0.999f) {
        std::memcpy(out_rgb, in1_rgb, nbytes);
        return 0;
    }

    std::lock_guard<std::mutex> lock(handle->proc_mutex);
    ncnn::Mat in0(width, height, const_cast<uint8_t*>(in0_rgb), static_cast<size_t>(3), 3);
    ncnn::Mat in1(width, height, const_cast<uint8_t*>(in1_rgb), static_cast<size_t>(3), 3);
    ncnn::Mat out(width, height, out_rgb, static_cast<size_t>(3), 3);
    return handle->rife->process(in0, in1, timestep, out);
}

int rife_process_flow(
    RifeHandle* handle,
    const uint8_t* in0_rgb,
    const uint8_t* in1_rgb,
    int width,
    int height,
    float timestep,
    uint16_t* out_flow_rgba16f,
    uint8_t* out_mask_u8
) {
    if (!handle || !handle->rife || !in0_rgb || !in1_rgb || !out_flow_rgba16f || !out_mask_u8 || width <= 0 || height <= 0) {
        return -1;
    }

    std::lock_guard<std::mutex> lock(handle->proc_mutex);
    ncnn::Mat in0(width, height, const_cast<uint8_t*>(in0_rgb), static_cast<size_t>(3), 3);
    ncnn::Mat in1(width, height, const_cast<uint8_t*>(in1_rgb), static_cast<size_t>(3), 3);
    return handle->rife->process_v4_flow(in0, in1, timestep, out_flow_rgba16f, out_mask_u8);
}

void rife_destroy(RifeHandle* handle) {
    if (!handle) return;
    {
        std::lock_guard<std::mutex> lock(handle->proc_mutex);
        delete handle->rife;
        handle->rife = nullptr;
    }
    delete handle;
#ifdef M_PURGE
    mallopt(M_PURGE, 0);
#endif
}
