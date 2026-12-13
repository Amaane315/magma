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
    vec2 px = pc.inv_size.xy;
    vec4 center = texture(u_mv_raw, v_uv);
    float lc = texture(u_luma_curr, v_uv).r;

    // If center failed FB consistency (occlusion / overlay / cut), stay strictly at 0 (no bleeding!)
    if (center.z < 0.12) {
        out_mv = vec4(0.0, 0.0, 0.0, center.w);
        return;
    }

    vec2 mv_acc = vec2(0.0);
    float conf_acc = 0.0;
    float w_sum = 0.0;
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            vec2 nuv = clamp(v_uv + vec2(float(dx), float(dy)) * px, vec2(0.002), vec2(0.998));
            vec4 s = texture(u_mv_raw, nuv);
            float ln = texture(u_luma_curr, nuv).r;
            float luma_w = exp(-abs(lc - ln) * 22.0);
            float vec_w = exp(-length((s.xy - center.xy) / max(px, vec2(0.0001))) * 1.4);
            float w = ((dx == 0 && dy == 0) ? 2.5 : 1.0) * luma_w * vec_w * (0.05 + s.z);
            mv_acc += s.xy * w;
            conf_acc += s.z * w;
            w_sum += w;
        }
    }
    vec2 clean_mv = mv_acc / max(w_sum, 0.0001);
    float clean_conf = clamp(conf_acc / max(w_sum, 0.0001), 0.0, 1.0);
    out_mv = vec4(clean_mv, clean_conf, center.w);
}
