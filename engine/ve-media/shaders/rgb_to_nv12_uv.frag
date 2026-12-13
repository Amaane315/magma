#version 450
precision mediump float;

layout(set = 0, binding = 0) uniform sampler2D u_rgb;
layout(location = 0) in highp vec2 v_uv;
layout(location = 0) out vec2 out_uv;

void main() {
    vec3 rgb = texture(u_rgb, v_uv).rgb;
    float cb = 0.501961 + dot(rgb, vec3(-0.100644, -0.338572,  0.439216));
    float cr = 0.501961 + dot(rgb, vec3( 0.439216, -0.398942, -0.040274));
    out_uv = clamp(vec2(cb, cr), 0.062745, 0.941176);
}
