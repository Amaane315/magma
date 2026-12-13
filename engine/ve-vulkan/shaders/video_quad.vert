#version 450

layout(push_constant) uniform VideoPush {
    vec4 rect;       // x, y, w, h (logical pixels)
    vec4 viewport;   // vw, vh, pre_rot_mode (0..3), video_rot_mode (0..3)
    vec4 uv_crop;    // u_scale, v_scale, fit_x, fit_y
    vec4 fx_color;   // exposure, contrast, saturation, vignette
    vec4 fx_geom;    // zoom, tilt_x, corner_radius_px, uv_swap_flag
    vec4 fx_extra;   // cas_sharpness, temp_warmth, tilt_y, lut_id
    vec4 fx_xform;   // pan_x, pan_y, rot_rad, pad
    uvec4 fx_wheels; // snorm4x8 packed: x=lift(rgby), y=gamma(rgby), z=gain(rgby), w=offset(rgby)
} pc;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec2 v_local_px;
layout(location = 2) out vec2 v_half_size;

const vec2 CORNERS[6] = vec2[](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main() {
    vec2 uv = CORNERS[gl_VertexIndex];
    vec2 size = pc.rect.zw;
    vec2 px = pc.rect.xy + uv * size;
    vec2 ndc = (px / max(pc.viewport.xy, vec2(1.0))) * 2.0 - 1.0;

    int rot = int(pc.viewport.z + 0.5);
    vec2 rot_ndc = ndc;
    if (rot == 1) {
        rot_ndc = vec2(-ndc.y, ndc.x);
    } else if (rot == 2) {
        rot_ndc = vec2(-ndc.x, -ndc.y);
    } else if (rot == 3) {
        rot_ndc = vec2(ndc.y, -ndc.x);
    }

    gl_Position = vec4(rot_ndc, 0.0, 1.0);
    v_uv = uv;
    v_half_size = size * 0.5;
    v_local_px = (uv - 0.5) * size;
}
