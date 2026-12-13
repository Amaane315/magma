#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_luma_prev;
layout(set = 0, binding = 1) uniform sampler2D u_luma_curr;

layout(push_constant) uniform FlowPush {
    vec4 inv_size; // 1.0/mv_w, 1.0/mv_h, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv; // (mv_x, mv_y, best_err, zero_err)

float patch_sad(vec2 uv, vec2 mv) {
    vec2 px = pc.inv_size.xy;
    vec2 p = uv - mv * 0.5;
    vec2 c = uv + mv * 0.5;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    float s = 0.0;
    s += abs(texture(u_luma_prev, clamp(p, lo, hi)).r - texture(u_luma_curr, clamp(c, lo, hi)).r) * 2.0;
    s += abs(texture(u_luma_prev, clamp(p + vec2( px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2( px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(-px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(-px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(0.0,  px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0,  px.y), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(0.0, -px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0, -px.y), lo, hi)).r);
    vec2 d = px * 1.5;
    s += abs(texture(u_luma_prev, clamp(p + vec2( d.x,  d.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2( d.x,  d.y), lo, hi)).r) * 0.75;
    s += abs(texture(u_luma_prev, clamp(p + vec2(-d.x,  d.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(-d.x,  d.y), lo, hi)).r) * 0.75;
    s += abs(texture(u_luma_prev, clamp(p + vec2( d.x, -d.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2( d.x, -d.y), lo, hi)).r) * 0.75;
    s += abs(texture(u_luma_prev, clamp(p + vec2(-d.x, -d.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(-d.x, -d.y), lo, hi)).r) * 0.75;
    return s * 0.111111;
}

void main() {
    const vec2 DIRS[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );

    vec2 px = pc.inv_size.xy;
    float zero_err = patch_sad(v_uv, vec2(0.0));
    if (zero_err < 0.010) {
        out_mv = vec4(0.0, 0.0, zero_err, zero_err);
        return;
    }

    vec2 best_mv = vec2(0.0);
    float best_err = zero_err;

    // 4-Level Coarse-to-Fine Search (covers up to +/-96px fast handheld motion on 1080p!)
    const float RADII[4] = float[](8.0, 4.0, 2.0, 0.8);
    const float BIAS[4]  = float[](0.006, 0.004, 0.002, 0.001);
    for (int lvl = 0; lvl < 4; lvl++) {
        vec2 base = best_mv;
        vec2 r = px * RADII[lvl];
        for (int i = 0; i < 8; i++) {
            vec2 mv = base + DIRS[i] * r;
            float e = patch_sad(v_uv, mv) + BIAS[lvl];
            if (e < best_err) {
                best_err = e;
                best_mv = mv;
            }
        }
    }

    // Parabolic sub-pixel refinement (0.1-texel precision -> silky smooth motion!)
    vec2 sub = px * 0.5;
    float ex_neg = patch_sad(v_uv, best_mv - vec2(sub.x, 0.0));
    float ex_pos = patch_sad(v_uv, best_mv + vec2(sub.x, 0.0));
    float ey_neg = patch_sad(v_uv, best_mv - vec2(0.0, sub.y));
    float ey_pos = patch_sad(v_uv, best_mv + vec2(0.0, sub.y));
    float dx = clamp(0.5 * (ex_neg - ex_pos) / max(ex_neg - 2.0 * best_err + ex_pos, 0.002), -0.5, 0.5);
    float dy = clamp(0.5 * (ey_neg - ey_pos) / max(ey_neg - 2.0 * best_err + ey_pos, 0.002), -0.5, 0.5);
    best_mv += vec2(dx * sub.x, dy * sub.y);

    // NEVER damp/scale best_mv by confidence (half-scaling MVs causes double-vision ghosting!)
    out_mv = vec4(best_mv, best_err, zero_err);
}
