#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform LumaPush {
    vec4 uv_crop; // u_scale, v_scale, step_u, step_v
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_ycg; // r=Y, g=Cb, b=Cr, a=GradMag

mediump float luma(mediump vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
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

    mediump vec3 avg = (c0 + c1 + c2 + c3) * 0.25;
    mediump float y = luma(avg);
    mediump float cb = clamp(0.5 + (avg.b - y) * 0.5389, 0.0, 1.0);
    mediump float cr = clamp(0.5 + (avg.r - y) * 0.6350, 0.0, 1.0);

    mediump float y0 = luma(c0), y1 = luma(c1), y2 = luma(c2), y3 = luma(c3);
    mediump float gx = ((y1 + y3) - (y0 + y2)) * 0.5;
    mediump float gy = ((y2 + y3) - (y0 + y1)) * 0.5;
    mediump float gmag = clamp(sqrt(gx * gx + gy * gy) * 2.5, 0.0, 1.0);
    out_ycg = vec4(y, cb, cr, gmag);
}
