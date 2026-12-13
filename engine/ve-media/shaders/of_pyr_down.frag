#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform PyrPush {
    vec4 inv_src; // 1.0/src_w, 1.0/src_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_yg;

void main() {
    vec2 off = pc.inv_src.xy * 0.5;
    vec2 lo = vec2(0.001);
    vec2 hi = vec2(0.999);
    mediump float y0 = texture(u_src, clamp(v_uv + vec2(-off.x, -off.y), lo, hi)).r;
    mediump float y1 = texture(u_src, clamp(v_uv + vec2( off.x, -off.y), lo, hi)).r;
    mediump float y2 = texture(u_src, clamp(v_uv + vec2(-off.x,  off.y), lo, hi)).r;
    mediump float y3 = texture(u_src, clamp(v_uv + vec2( off.x,  off.y), lo, hi)).r;
    mediump float y  = (y0 + y1 + y2 + y3) * 0.25;
    mediump float gx = ((y1 + y3) - (y0 + y2)) * 0.5;
    mediump float gy = ((y2 + y3) - (y0 + y1)) * 0.5;
    out_yg = vec4(y, clamp(gx * 0.5 + 0.5, 0.0, 1.0), clamp(gy * 0.5 + 0.5, 0.0, 1.0), 1.0);
}
