#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_mv_l0;   // RGBA16F (Fx, Fy, Bx, By)
layout(set = 0, binding = 1) uniform sampler2D u_prev_l2; // 40x22 L2 luma+grad
layout(set = 0, binding = 2) uniform sampler2D u_curr_l2; // 40x22 L2 luma+grad

layout(push_constant) uniform MergePush {
    vec4 inv_l0; // 1.0/mv_w, 1.0/mv_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv; // (mv_x, mv_y, conf_p, conf_c)

void main() {
    // 1. Sparse 16-tap Global Scene-Cut Detector on 40x22 L2 pyramid (kills fake per-pixel cut_gate!)
    float global_sad = 0.0;
    for (int gy = 0; gy < 4; gy++) {
        float y = 0.125 + float(gy) * 0.25;
        for (int gx = 0; gx < 4; gx++) {
            float x = 0.125 + float(gx) * 0.25;
            vec2 guv = vec2(x, y);
            global_sad += abs(texture(u_prev_l2, guv).r - texture(u_curr_l2, guv).r);
        }
    }
    global_sad *= 0.0625;
    if (global_sad > 0.26) {
        // True global scene cut: cleanly snap to nearest frame (zero ghosting!)
        out_mv = vec4(0.0, 0.0, 0.0, 0.0);
        return;
    }

    vec2 px = max(pc.inv_l0.xy, vec2(0.0001));
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);

    vec4 fb = texture(u_mv_l0, v_uv);
    vec2 F = fb.xy; // I0 -> I1
    vec2 B = fb.zw; // I1 -> I0

    // 2. TRUE Warped Forward-Backward Consistency:
    //    F(x) + B(x + F(x)) == 0   AND   B(x) + F(x + B(x)) == 0
    vec2 B_at_dst = texture(u_mv_l0, clamp(v_uv + F, lo, hi)).zw;
    vec2 F_at_src = texture(u_mv_l0, clamp(v_uv + B, lo, hi)).xy;

    float err_fb = length((F + B_at_dst) / px);
    float err_bf = length((B + F_at_src) / px);

    // Gentle confidence curve: real fast motion (<1.8 texel residual) keeps ~1.0 confidence!
    float c_fwd = 1.0 - smoothstep(1.4, 5.2, err_fb);
    float c_bwd = 1.0 - smoothstep(1.4, 5.2, err_bf);

    // Canonical velocity V (pointing I0 -> I1): V_fwd = F, V_bwd = -B
    float w_f = c_fwd + 0.08;
    float w_b = c_bwd + 0.08;
    vec2 mv = (F * w_f + (-B) * w_b) / (w_f + w_b);

    // Disocclusion weights:
    // - Both valid: conf_p ~ 1, conf_c ~ 1 -> symmetric bilateral warp
    // - Only fwd valid (occluded in I1): conf_p high, conf_c low -> clean I0 warp
    // - Only bwd valid (revealed in I1): conf_p low, conf_c high -> clean I1 warp
    float conf_p = clamp(max(c_fwd, 0.15 * c_bwd), 0.05, 1.0);
    float conf_c = clamp(max(c_bwd, 0.15 * c_fwd), 0.05, 1.0);
    out_mv = vec4(mv, conf_p, conf_c);
}
