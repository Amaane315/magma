#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_mv_raw;
layout(set = 0, binding = 1) uniform sampler2D u_luma_curr;

layout(push_constant) uniform SmoothPush {
    vec4 inv_size; // 1.0/mv_w, 1.0/mv_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv;

void main() {
    vec2 px = pc.inv_size.xy;
    vec4 center = texture(u_mv_raw, v_uv);
    float lc = texture(u_luma_curr, v_uv).r;

    // Pass 1: Edge-aware local consensus vector
    vec2 mean_mv = vec2(0.0);
    float w_sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 nuv = clamp(v_uv + vec2(float(dx), float(dy)) * px, vec2(0.002), vec2(0.998));
            vec4 s = texture(u_mv_raw, nuv);
            float ln = texture(u_luma_curr, nuv).r;
            // Bilateral luma weight stops foreground head vectors from bleeding into background!
            float luma_w = exp(-abs(lc - ln) * 18.0);
            float err_w = 1.0 / (0.02 + s.z * 4.0);
            float w = ((dx == 0 && dy == 0) ? 2.0 : 1.0) * luma_w * err_w;
            mean_mv += s.xy * w;
            w_sum += w;
        }
    }
    mean_mv /= max(w_sum, 0.0001);

    // Pass 2: Outlier-rejected bilateral refinement
    vec2 clean_mv = vec2(0.0);
    float err_acc = 0.0;
    float cw_sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 nuv = clamp(v_uv + vec2(float(dx), float(dy)) * px, vec2(0.002), vec2(0.998));
            vec4 s = texture(u_mv_raw, nuv);
            float ln = texture(u_luma_curr, nuv).r;
            float luma_w = exp(-abs(lc - ln) * 18.0);
            float vec_w = exp(-length(s.xy - mean_mv) * 85.0);
            float err_w = 1.0 / (0.02 + s.z * 4.0);
            float w = luma_w * vec_w * err_w;
            clean_mv += s.xy * w;
            err_acc += s.z * w;
            cw_sum += w;
        }
    }
    clean_mv /= max(cw_sum, 0.0001);
    float clean_err = err_acc / max(cw_sum, 0.0001);
    out_mv = vec4(clean_mv, clean_err, center.w);
}
