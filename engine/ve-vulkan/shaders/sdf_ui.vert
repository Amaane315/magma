#version 450

layout(location = 0) in vec4 in_rect;   // x, y, w, h (logical pixels)
layout(location = 1) in vec4 in_color;  // rgba
layout(location = 2) in vec4 in_border; // rgba
layout(location = 3) in vec4 in_params; // radius, border_px, style_id, aux

layout(push_constant) uniform PushData {
    vec2 viewport;  // logical landscape width, height
    float time_sec;
    float playhead; // normalized 0..1
    vec4 fx_color;  // exposure, contrast, saturation, vignette
    vec4 fx_geom;   // zoom, tilt_x, pre_rot_mode (0=ID,1=90,2=180,3=270), playing
} pc;

layout(location = 0) out vec2 v_local_px;
layout(location = 1) out vec2 v_half_size;
layout(location = 2) out vec4 v_color;
layout(location = 3) out vec4 v_border;
layout(location = 4) out vec4 v_params;
layout(location = 5) out vec2 v_uv;

const vec2 CORNERS[6] = vec2[](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main() {
    vec2 uv = CORNERS[gl_VertexIndex];
    vec2 size = in_rect.zw;
    vec2 px = in_rect.xy + uv * size;
    vec2 ndc = (px / max(pc.viewport, vec2(1.0))) * 2.0 - 1.0;

    // Zero-overhead Android Vulkan Pre-Rotation (matches SurfaceFlinger HWC panel)
    int rot = int(pc.fx_geom.z + 0.5);
    vec2 rot_ndc = ndc;
    if (rot == 1) {
        rot_ndc = vec2(-ndc.y, ndc.x);
    } else if (rot == 2) {
        rot_ndc = vec2(-ndc.x, -ndc.y);
    } else if (rot == 3) {
        rot_ndc = vec2(ndc.y, -ndc.x);
    }

    gl_Position = vec4(rot_ndc, 0.0, 1.0);

    v_half_size = size * 0.5;
    v_local_px = (uv - 0.5) * size;
    v_color = in_color;
    v_border = in_border;
    v_params = in_params;
    v_uv = uv;
}
