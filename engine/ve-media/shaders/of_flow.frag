#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_luma_prev;
layout(set = 0, binding = 1) uniform sampler2D u_luma_curr;

layout(push_constant) uniform FlowPush {
    vec4 inv_size; // 1.0/mv_w, 1.0/mv_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv; // (mv_x, mv_y, confidence 0..1, zero_err)

// Forward anchored 5-tap patch: u_luma_prev(uv) is FIXED (cannot teleport onto sky/dirt!)
float sad_fwd(vec2 uv, vec2 mv) {
    vec2 px = pc.inv_size.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 c = uv + mv;
    float s = 0.0;
    s += abs(texture(u_luma_prev, clamp(uv, lo, hi)).r - texture(u_luma_curr, clamp(c, lo, hi)).r) * 2.0;
    s += abs(texture(u_luma_prev, clamp(uv + vec2( px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2( px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(uv + vec2(-px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(-px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(uv + vec2(0.0,  px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0,  px.y), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(uv + vec2(0.0, -px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0, -px.y), lo, hi)).r);
    return s * 0.166667;
}

// Backward anchored 5-tap patch: u_luma_curr(uv) is FIXED!
float sad_bwd(vec2 uv, vec2 mv) {
    vec2 px = pc.inv_size.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 p = uv - mv;
    float s = 0.0;
    s += abs(texture(u_luma_curr, clamp(uv, lo, hi)).r - texture(u_luma_prev, clamp(p, lo, hi)).r) * 2.0;
    s += abs(texture(u_luma_curr, clamp(uv + vec2( px.x, 0.0), lo, hi)).r - texture(u_luma_prev, clamp(p + vec2( px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_curr, clamp(uv + vec2(-px.x, 0.0), lo, hi)).r - texture(u_luma_prev, clamp(p + vec2(-px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_curr, clamp(uv + vec2(0.0,  px.y), lo, hi)).r - texture(u_luma_prev, clamp(p + vec2(0.0,  px.y), lo, hi)).r);
    s += abs(texture(u_luma_curr, clamp(uv + vec2(0.0, -px.y), lo, hi)).r - texture(u_luma_prev, clamp(p + vec2(0.0, -px.y), lo, hi)).r);
    return s * 0.166667;
}

void main() {
    const vec2 DIRS[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );

    vec2 px = pc.inv_size.xy;
    float zero_err = sad_fwd(v_uv, vec2(0.0));
    if (zero_err < 0.014) {
        out_mv = vec4(0.0, 0.0, 1.0, zero_err);
        return;
    }

    // Tight physical 60fps->120fps search radius (+/-4.8 texels = +/-32px on 1080p)
    const float RADII[3] = float[](2.6, 1.3, 0.6);
    float max_r = length(px * 4.8);

    // 1. Anchored Forward Search (I0 fixed at v_uv)
    vec2 v_fwd = vec2(0.0);
    float e_fwd = zero_err;
    for (int lvl = 0; lvl < 3; lvl++) {
        vec2 base = v_fwd;
        vec2 r = px * RADII[lvl];
        for (int i = 0; i < 8; i++) {
            vec2 cand = base + DIRS[i] * r;
            float reg = 0.025 * (length(cand) / max(max_r, 0.0001));
            float e = sad_fwd(v_uv, cand) + reg;
            if (e < e_fwd) { e_fwd = e; v_fwd = cand; }
        }
    }

    // 2. Anchored Backward Search (I1 fixed at v_uv)
    vec2 v_bwd = vec2(0.0);
    float e_bwd = zero_err;
    for (int lvl = 0; lvl < 3; lvl++) {
        vec2 base = v_bwd;
        vec2 r = px * RADII[lvl];
        for (int i = 0; i < 8; i++) {
            vec2 cand = base + DIRS[i] * r;
            float reg = 0.025 * (length(cand) / max(max_r, 0.0001));
            float e = sad_bwd(v_uv, cand) + reg;
            if (e < e_bwd) { e_bwd = e; v_bwd = cand; }
        }
    }

    // 3. Forward-Backward Consistency Gate:
    // Real motion agrees forward & backward; occlusions / scene cuts / overlays disagree -> conf = 0!
    float fb_diff = length((v_fwd - v_bwd) / max(px, vec2(0.0001)));
    float best_err = 0.5 * (e_fwd + e_bwd);
    float gain_ratio = best_err / max(zero_err, 0.001);

    float c_fb   = 1.0 - smoothstep(0.9, 2.2, fb_diff);
    float c_err  = 1.0 - smoothstep(0.045, 0.11, best_err);
    float c_gain = 1.0 - smoothstep(0.72, 0.96, gain_ratio);
    float conf = clamp(c_fb * c_err * c_gain, 0.0, 1.0);

    vec2 mv_out = (conf > 0.15) ? (0.5 * (v_fwd + v_bwd)) : vec2(0.0);
    out_mv = vec4(mv_out, conf, zero_err);
}
