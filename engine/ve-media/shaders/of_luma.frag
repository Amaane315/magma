#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform LumaPush {
    vec4 uv_crop; // u_scale, v_scale, step_u, step_v
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump float out_luma;

mediump float luma(mediump vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
    vec2 base = v_uv * pc.uv_crop.xy;
    vec2 off = pc.uv_crop.zw;
    vec2 lo = vec2(0.0005);
    vec2 hi = max(pc.uv_crop.xy - vec2(0.0005), lo);
    mediump float y0 = luma(texture(u_src, clamp(base + vec2(-off.x, -off.y), lo, hi)).rgb);
    mediump float y1 = luma(texture(u_src, clamp(base + vec2( off.x, -off.y), lo, hi)).rgb);
    mediump float y2 = luma(texture(u_src, clamp(base + vec2(-off.x,  off.y), lo, hi)).rgb);
    mediump float y3 = luma(texture(u_src, clamp(base + vec2( off.x,  off.y), lo, hi)).rgb);
    out_luma = (y0 + y1 + y2 + y3) * 0.25;
}
