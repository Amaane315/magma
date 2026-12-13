#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_src;

layout(push_constant) uniform LumaPush {
    vec4 uv_crop; // u_scale, v_scale, step_u, step_v
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_yg; // r=Y, g=Gx*0.5+0.5, b=Gy*0.5+0.5, a=1.0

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
    mediump float y  = (y0 + y1 + y2 + y3) * 0.25;
    mediump float gx = ((y1 + y3) - (y0 + y2)) * 0.5;
    mediump float gy = ((y2 + y3) - (y0 + y1)) * 0.5;
    out_yg = vec4(y, clamp(gx * 0.5 + 0.5, 0.0, 1.0), clamp(gy * 0.5 + 0.5, 0.0, 1.0), 1.0);
}
