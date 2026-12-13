#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_mv_l0;   // RGBA16F (Fx, Fy, Bx, By)
layout(set = 0, binding = 1) uniform sampler2D u_prev_l2; // 40x22 L2 (Y, Cb, Cr, Grad)
layout(set = 0, binding = 2) uniform sampler2D u_curr_l2; // 40x22 L2 (Y, Cb, Cr, Grad)

layout(push_constant) uniform MergePush {
    vec4 inv_l0; // 1.0/mv_w, 1.0/mv_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv; // (mv_x, mv_y, conf_p, conf_c)

void main() {
    // 1. Calibrated 16-tap Global Scene-Cut Detector (triggers on true cuts, NEVER on normal fast pans!)
    float global_sad = 0.0;
    float cut_hits = 0.0;
    for (int gy = 0; gy < 4; gy++) {
        float y = 0.125 + float(gy) * 0.25;
        for (int gx = 0; gx < 4; gx++) {
            float x = 0.125 + float(gx) * 0.25;
            vec2 guv = vec2(x, y);
            vec3 a = texture(u_prev_l2, guv).rgb;
            vec3 b = texture(u_curr_l2, guv).rgb;
            float d = abs(a.r - b.r) + 1.0 * (abs(a.g - b.g) + abs(a.b - b.b));
            global_sad += d;
            if (d > 0.24) cut_hits += 1.0;
        }
    }
    global_sad *= 0.0625;
    if (global_sad > 0.30 || cut_hits >= 11.0) {
        out_mv = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    vec2 px = max(pc.inv_l0.xy, vec2(0.0001));
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);

    vec4 fb = texture(u_mv_l0, v_uv);
    vec2 F = fb.xy;
    vec2 B = fb.zw;

    // 2. TRUE Warped Forward-Backward Consistency:
    vec2 B_at_dst = texture(u_mv_l0, clamp(v_uv + F, lo, hi)).zw;
    vec2 F_at_src = texture(u_mv_l0, clamp(v_uv + B, lo, hi)).xy;

    float err_fb = length((F + B_at_dst) / px);
    float err_bf = length((B + F_at_src) / px);

    float c_fwd = 1.0 - smoothstep(1.4, 4.4, err_fb);
    float c_bwd = 1.0 - smoothstep(1.4, 4.4, err_bf);

    float w_f = c_fwd + 0.05;
    float w_b = c_bwd + 0.05;
    vec2 mv = (F * w_f + (-B) * w_b) / (w_f + w_b);

    // Zero out completely incoherent vectors (popping overlays / unmatchable edges)
    if (max(c_fwd, c_bwd) < 0.12) {
        mv = vec2(0.0);
    }

    float conf_p = clamp(c_fwd, 0.02, 1.0);
    float conf_c = clamp(c_bwd, 0.02, 1.0);
    out_mv = vec4(mv, conf_p, conf_c);
}
