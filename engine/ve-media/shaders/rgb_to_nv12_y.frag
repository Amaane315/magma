#version 450
precision mediump float;

layout(set = 0, binding = 0) uniform sampler2D u_rgb;

layout(push_constant) uniform YPush {
    highp vec4 params; // 1.0/dst_w, 1.0/dst_h, interp_sharp_boost, 0.0
} pc;

layout(location = 0) in highp vec2 v_uv;
layout(location = 0) out float out_y;

float to_y(vec3 rgb) {
    return 0.062745 + dot(rgb, vec3(0.182586, 0.614231, 0.062007));
}

void main() {
    float yc = to_y(texture(u_rgb, v_uv).rgb);
    float boost = pc.params.z;
    if (boost > 0.01) {
        highp vec2 d = pc.params.xy;
        float yn = to_y(texture(u_rgb, clamp(v_uv + vec2(0.0, -d.y), vec2(0.001), vec2(0.999))).rgb);
        float ys = to_y(texture(u_rgb, clamp(v_uv + vec2(0.0,  d.y), vec2(0.001), vec2(0.999))).rgb);
        float yw = to_y(texture(u_rgb, clamp(v_uv + vec2(-d.x, 0.0), vec2(0.001), vec2(0.999))).rgb);
        float ye = to_y(texture(u_rgb, clamp(v_uv + vec2( d.x, 0.0), vec2(0.001), vec2(0.999))).rgb);
        float avg = (yn + ys + yw + ye) * 0.25;
        yc = yc + (yc - avg) * boost;
    }
    out_y = clamp(yc, 0.062745, 0.921569);
}
