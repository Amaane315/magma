#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_mv_raw;

layout(push_constant) uniform SmoothPush {
    vec4 inv_size; // 1.0/160.0, 1.0/90.0, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv;

void main() {
    vec2 px = pc.inv_size.xy;
    vec4 center = texture(u_mv_raw, v_uv);

    // 3x3 spatial weighted average with outlier rejection against neighborhood mean
    vec2 mean_mv = vec2(0.0);
    float w_sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 off = vec2(float(dx), float(dy)) * px;
            vec4 s = texture(u_mv_raw, clamp(v_uv + off, vec2(0.002), vec2(0.998)));
            float w = (dx == 0 && dy == 0) ? 2.0 : 1.0;
            w *= (0.25 + s.z);
            mean_mv += s.xy * w;
            w_sum += w;
        }
    }
    mean_mv /= max(w_sum, 0.001);

    // Second pass: reject isolated false-match outlier vectors far from local neighborhood
    vec2 clean_mv = vec2(0.0);
    float cw_sum = 0.0;
    float conf_sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 off = vec2(float(dx), float(dy)) * px;
            vec4 s = texture(u_mv_raw, clamp(v_uv + off, vec2(0.002), vec2(0.998)));
            float dist = length(s.xy - mean_mv);
            float inlier = exp(-dist * 120.0) * (0.25 + s.z);
            clean_mv += s.xy * inlier;
            conf_sum += s.z * inlier;
            cw_sum += inlier;
        }
    }
    clean_mv /= max(cw_sum, 0.001);
    float clean_conf = conf_sum / max(cw_sum, 0.001);
    out_mv = vec4(clean_mv, clean_conf, center.w);
}
