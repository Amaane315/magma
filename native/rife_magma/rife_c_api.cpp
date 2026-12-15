#include "rife_c_api.h"
#include "rife.h"
#include "gpu.h"

#include <cstdio>
#include <cstring>
#include <mutex>
#include <new>
#include <string>

namespace {
std::mutex g_gpu_mutex;
int g_gpu_refcount = 0;

bool file_readable(const std::string& path) {
    std::FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    std::fclose(fp);
    return true;
}
} // namespace

struct RifeHandle {
    RIFE* rife;
    bool used_gpu;
    std::mutex proc_mutex;
};

int rife_get_gpu_count(void) {
    std::lock_guard<std::mutex> lock(g_gpu_mutex);
    bool temp_init = false;
    if (g_gpu_refcount == 0) {
        ncnn::create_gpu_instance();
        temp_init = true;
    }
    int count = ncnn::get_gpu_count();
    if (temp_init) {
        ncnn::destroy_gpu_instance();
    }
    return count;
}

RifeHandle* rife_create(
    const char* model_dir,
    int gpu_id,
    int num_threads,
    int padding,
    int uhd_mode
) {
    if (!model_dir || model_dir[0] == '\0') {
        return nullptr;
    }

    std::string dir(model_dir);
    if (!file_readable(dir + "/flownet.param") || !file_readable(dir + "/flownet.bin")) {
        return nullptr;
    }

    int eff_gpu = -1;
    bool used_gpu = false;
    {
        std::lock_guard<std::mutex> lock(g_gpu_mutex);
        if (gpu_id >= 0) {
            if (g_gpu_refcount == 0) {
                ncnn::create_gpu_instance();
            }
            int gpu_count = ncnn::get_gpu_count();
            if (gpu_count > 0) {
                eff_gpu = (gpu_id < gpu_count) ? gpu_id : ncnn::get_default_gpu_index();
                if (eff_gpu < 0 || eff_gpu >= gpu_count) eff_gpu = 0;
                g_gpu_refcount++;
                used_gpu = true;
            } else if (g_gpu_refcount == 0) {
                ncnn::destroy_gpu_instance();
            }
        }
    }

    // Strict 1-thread Vulkan cap to eliminate mobile VRAM spikes/OOM
    int eff_threads = used_gpu ? 1 : (num_threads > 0 ? num_threads : 2);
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
        if (used_gpu) {
            std::lock_guard<std::mutex> lock(g_gpu_mutex);
            if (--g_gpu_refcount == 0) ncnn::destroy_gpu_instance();
        }
        return nullptr;
    }

    if (rife->load(dir) != 0) {
        delete rife;
        if (used_gpu) {
            std::lock_guard<std::mutex> lock(g_gpu_mutex);
            if (--g_gpu_refcount == 0) ncnn::destroy_gpu_instance();
        }
        return nullptr;
    }

    RifeHandle* h = new (std::nothrow) RifeHandle();
    if (!h) {
        delete rife;
        if (used_gpu) {
            std::lock_guard<std::mutex> lock(g_gpu_mutex);
            if (--g_gpu_refcount == 0) ncnn::destroy_gpu_instance();
        }
        return nullptr;
    }
    h->rife = rife;
    h->used_gpu = used_gpu;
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
    // Explicit copy bypass: upstream RIFE::process_v4 shallow-assigns Mat on t==0/1 without copying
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

void rife_destroy(RifeHandle* handle) {
    if (!handle) return;
    bool used_gpu = handle->used_gpu;
    {
        std::lock_guard<std::mutex> lock(handle->proc_mutex);
        delete handle->rife;
        handle->rife = nullptr;
    }
    delete handle;
    if (used_gpu) {
        std::lock_guard<std::mutex> lock(g_gpu_mutex);
        if (g_gpu_refcount > 0 && --g_gpu_refcount == 0) {
            ncnn::destroy_gpu_instance();
        }
    }
}
