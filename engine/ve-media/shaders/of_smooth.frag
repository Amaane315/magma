#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_mv_raw;
layout(set = 0, binding = 1) uniform sampler2D u_luma_curr;

layout(push_constant) uniform SmoothPush {
    vec4 inv_size;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv;

void main() {
    vec2 px = max(pc.inv_size.xy, vec2(0.0001));
    vec4 center = texture(u_mv_raw, v_uv);

    // Global scene-cut sentinel (both conf == 0): preserve untouched!
    if (center.z + center.w < 0.02) {
        out_mv = vec4(0.0);
        return;
    }

    // 1. 3x3 Vector Median (eliminates stray outlier spikes without blurring motion boundaries!)
    vec2 vecs[9];
    vec4 samples[9];
    float lumas[9];
    int idx = 0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 nuv = clamp(v_uv + vec2(float(dx), float(dy)) * px, vec2(0.002), vec2(0.998));
            vec4 s = texture(u_mv_raw, nuv);
            samples[idx] = s;
            vecs[idx] = s.xy;
            lumas[idx] = texture(u_luma_curr, nuv).r;
            idx++;
        }
    }

    int best_i = 4;
    float best_d = 1e9;
    for (int i = 0; i < 9; i++) {
        float d = 0.0;
        vec2 vi = vecs[i];
        for (int j = 0; j < 9; j++) {
            d += length(vi - vecs[j]);
        }
        if (d < best_d) {
            best_d = d;
            best_i = i;
        }
    }
    vec2 med_mv = vecs[best_i];
    float lc = lumas[4];

    // 2. Edge-aware bilateral polish around median vector
    vec2 mv_acc = vec2(0.0);
    float cp_acc = 0.0;
    float cc_acc = 0.0;
    float w_sum = 0.0;
    for (int i = 0; i < 9; i++) {
        float luma_w = exp(-abs(lc - lumas[i]) * 18.0);
        float vec_w = exp(-length((vecs[i] - med_mv) / px) * 0.9);
        float w = ((i == 4) ? 2.0 : 1.0) * luma_w * vec_w * (0.1 + samples[i].z + samples[i].w);
        mv_acc += vecs[i] * w;
        cp_acc += samples[i].z * w;
        cc_acc += samples[i].w * w;
        w_sum += w;
    }
    float inv_w = 1.0 / max(w_sum, 0.0001);
    out_mv = vec4(mv_acc * inv_w, clamp(cp_acc * inv_w, 0.05, 1.0), clamp(cc_acc * inv_w, 0.05, 1.0));
}
