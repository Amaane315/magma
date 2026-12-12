#version 450

layout(location = 0) in vec4 in_rect;   // x, y, w, h (pixels)
layout(location = 1) in vec4 in_color;  // rgba
layout(location = 2) in vec4 in_border; // rgba
layout(location = 3) in vec4 in_params; // radius, border_px, style_id, aux

layout(push_constant) uniform PushData {
    vec2 viewport;
    float time_sec;
    float playhead;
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
    gl_Position = vec4(ndc, 0.0, 1.0);

    v_half_size = size * 0.5;
    v_local_px = (uv - 0.5) * size;
    v_color = in_color;
    v_border = in_border;
    v_params = in_params;
    v_uv = uv;
}
