#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_luma_prev;
layout(set = 0, binding = 1) uniform sampler2D u_luma_curr;

layout(push_constant) uniform FlowPush {
    vec4 inv_size; // 1.0/160.0, 1.0/90.0, 0, 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_mv; // (mv_x, mv_y, confidence, zero_sad)

float patch_sad(vec2 uv, vec2 mv) {
    vec2 px = pc.inv_size.xy;
    vec2 p = uv - mv * 0.5;
    vec2 c = uv + mv * 0.5;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    float s = 0.0;
    s += abs(texture(u_luma_prev, clamp(p, lo, hi)).r - texture(u_luma_curr, clamp(c, lo, hi)).r) * 1.5;
    s += abs(texture(u_luma_prev, clamp(p + vec2( px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2( px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(-px.x, 0.0), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(-px.x, 0.0), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(0.0,  px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0,  px.y), lo, hi)).r);
    s += abs(texture(u_luma_prev, clamp(p + vec2(0.0, -px.y), lo, hi)).r - texture(u_luma_curr, clamp(c + vec2(0.0, -px.y), lo, hi)).r);
    return s * 0.1818;
}

void main() {
    const vec2 DIRS[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );

    vec2 px = pc.inv_size.xy;
    float zero_err = patch_sad(v_uv, vec2(0.0));
    if (zero_err < 0.012) {
        out_mv = vec4(0.0, 0.0, 1.0, zero_err);
        return;
    }

    vec2 best_mv = vec2(0.0);
    float best_err = zero_err;

    // Level 1: Coarse search (+/- 4.5 texels of 160x90 ~= +/- 54px on 1080p)
    vec2 r1 = px * 4.5;
    for (int i = 0; i < 8; i++) {
        vec2 mv = DIRS[i] * r1;
        float e = patch_sad(v_uv, mv) + 0.008;
        if (e < best_err) { best_err = e; best_mv = mv; }
    }

    // Level 2: Medium refinement (+/- 2.0 texels)
    vec2 base2 = best_mv;
    vec2 r2 = px * 2.0;
    for (int i = 0; i < 8; i++) {
        vec2 mv = base2 + DIRS[i] * r2;
        float e = patch_sad(v_uv, mv) + 0.004;
        if (e < best_err) { best_err = e; best_mv = mv; }
    }

    // Level 3: Sub-block refinement (+/- 0.75 texels)
    vec2 base3 = best_mv;
    vec2 r3 = px * 0.75;
    for (int i = 0; i < 8; i++) {
        vec2 mv = base3 + DIRS[i] * r3;
        float e = patch_sad(v_uv, mv) + 0.001;
        if (e < best_err) { best_err = e; best_mv = mv; }
    }

    float conf = clamp(1.0 - smoothstep(0.06, 0.28, best_err), 0.0, 1.0);
    out_mv = vec4(best_mv * conf, conf, zero_err);
}
