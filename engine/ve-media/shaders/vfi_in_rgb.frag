#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform VfiInPush {
    vec4 uv_crop; // u_scale, v_scale, step_u, step_v
    vec4 flags;   // uv_swap_flag, 0, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_rgb;

mediump vec3 fix_bt709_uv_swap(mediump vec3 c) {
    mediump float y = dot(c, vec3(0.2126, 0.7152, 0.0722));
    mediump float u_true = (c.r - y) * 0.63500127;
    mediump float v_true = (c.b - y) * 0.53890925;
    return clamp(vec3(
        y + 1.5748 * v_true,
        y - 0.187324 * u_true - 0.468124 * v_true,
        y + 1.8556 * u_true
    ), 0.0, 1.0);
}

void main() {
    vec2 base = v_uv * pc.uv_crop.xy;
    vec2 off = pc.uv_crop.zw;
    vec2 lo = vec2(0.0005);
    vec2 hi = max(pc.uv_crop.xy - vec2(0.0005), lo);
    mediump vec3 c0 = texture(u_src, clamp(base + vec2(-off.x, -off.y), lo, hi)).rgb;
    mediump vec3 c1 = texture(u_src, clamp(base + vec2( off.x, -off.y), lo, hi)).rgb;
    mediump vec3 c2 = texture(u_src, clamp(base + vec2(-off.x,  off.y), lo, hi)).rgb;
    mediump vec3 c3 = texture(u_src, clamp(base + vec2( off.x,  off.y), lo, hi)).rgb;
    mediump vec3 avg = clamp((c0 + c1 + c2 + c3) * 0.25, 0.0, 1.0);
    if (pc.flags.x > 0.5) avg = fix_bt709_uv_swap(avg);
    out_rgb = vec4(avg, 0.0);
}
