#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform PyrPush {
    vec4 inv_src; // 1.0/src_w, 1.0/src_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_ycg;

void main() {
    vec2 off = pc.inv_src.xy * 0.5;
    vec2 lo = vec2(0.001);
    vec2 hi = vec2(0.999);
    mediump vec4 s0 = texture(u_src, clamp(v_uv + vec2(-off.x, -off.y), lo, hi));
    mediump vec4 s1 = texture(u_src, clamp(v_uv + vec2( off.x, -off.y), lo, hi));
    mediump vec4 s2 = texture(u_src, clamp(v_uv + vec2(-off.x,  off.y), lo, hi));
    mediump vec4 s3 = texture(u_src, clamp(v_uv + vec2( off.x,  off.y), lo, hi));

    mediump vec3 ycc = (s0.rgb + s1.rgb + s2.rgb + s3.rgb) * 0.25;
    mediump float gx = ((s1.r + s3.r) - (s0.r + s2.r)) * 0.5;
    mediump float gy = ((s2.r + s3.r) - (s0.r + s1.r)) * 0.5;
    mediump float gmag = clamp(sqrt(gx * gx + gy * gy) * 2.5, 0.0, 1.0);
    out_ycg = vec4(ycc, gmag);
}
