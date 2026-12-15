#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform VfiInPush {
    vec4 uv_crop; // u_scale, v_scale, step_u, step_v
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_rgb;

void main() {
    vec2 base = v_uv * pc.uv_crop.xy;
    vec2 off = pc.uv_crop.zw;
    vec2 lo = vec2(0.0005);
    vec2 hi = max(pc.uv_crop.xy - vec2(0.0005), lo);
    mediump vec3 c0 = texture(u_src, clamp(base + vec2(-off.x, -off.y), lo, hi)).rgb;
    mediump vec3 c1 = texture(u_src, clamp(base + vec2( off.x, -off.y), lo, hi)).rgb;
    mediump vec3 c2 = texture(u_src, clamp(base + vec2(-off.x,  off.y), lo, hi)).rgb;
    mediump vec3 c3 = texture(u_src, clamp(base + vec2( off.x,  off.y), lo, hi)).rgb;
    out_rgb = vec4(clamp((c0 + c1 + c2 + c3) * 0.25, 0.0, 1.0), 0.0);
}
