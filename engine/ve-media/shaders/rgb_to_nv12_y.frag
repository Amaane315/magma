#version 450
precision mediump float;

layout(set = 0, binding = 0) uniform sampler2D u_rgb;
layout(location = 0) in highp vec2 v_uv;
layout(location = 0) out float out_y;

void main() {
    vec3 rgb = texture(u_rgb, v_uv).rgb;
    out_y = clamp(0.062745 + dot(rgb, vec3(0.182586, 0.614231, 0.062007)), 0.062745, 0.921569);
}
