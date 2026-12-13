#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_prev;  // (Y, Gx, Gy) at current level
layout(set = 0, binding = 1) uniform sampler2D u_curr;  // (Y, Gx, Gy) at current level
layout(set = 0, binding = 2) uniform sampler2D u_prior; // (Fx, Fy, Bx, By) from coarser level

layout(push_constant) uniform FlowPush {
    vec4 params; // 1.0/w, 1.0/h, has_prior (0.0 or 1.0), coarse_step_scale
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_fb; // (Fx, Fy, Bx, By) in normalized UV space

// Illumination-invariant (Y + 1.5*Grad) 5-tap patch distance
float diff_yg(vec3 a, vec3 b) {
    return abs(a.r - b.r) + 2.5 * (abs(a.g - b.g) + abs(a.b - b.b));
}

// Forward cost: I0(uv) anchored -> I1(uv + mv)
float cost_fwd(vec2 uv, vec2 mv) {
    vec2 px = pc.params.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 c = uv + mv;
    float s = diff_yg(texture(u_prev, clamp(uv, lo, hi)).rgb, texture(u_curr, clamp(c, lo, hi)).rgb) * 2.0;
    s += diff_yg(texture(u_prev, clamp(uv + vec2( px.x, 0.0), lo, hi)).rgb, texture(u_curr, clamp(c + vec2( px.x, 0.0), lo, hi)).rgb);
    s += diff_yg(texture(u_prev, clamp(uv + vec2(-px.x, 0.0), lo, hi)).rgb, texture(u_curr, clamp(c + vec2(-px.x, 0.0), lo, hi)).rgb);
    s += diff_yg(texture(u_prev, clamp(uv + vec2(0.0,  px.y), lo, hi)).rgb, texture(u_curr, clamp(c + vec2(0.0,  px.y), lo, hi)).rgb);
    s += diff_yg(texture(u_prev, clamp(uv + vec2(0.0, -px.y), lo, hi)).rgb, texture(u_curr, clamp(c + vec2(0.0, -px.y), lo, hi)).rgb);
    return s * 0.166667;
}

// Backward cost: I1(uv) anchored -> I0(uv + mv)  (note: B = -F for constant motion)
float cost_bwd(vec2 uv, vec2 mv) {
    vec2 px = pc.params.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 p = uv + mv;
    float s = diff_yg(texture(u_curr, clamp(uv, lo, hi)).rgb, texture(u_prev, clamp(p, lo, hi)).rgb) * 2.0;
    s += diff_yg(texture(u_curr, clamp(uv + vec2( px.x, 0.0), lo, hi)).rgb, texture(u_prev, clamp(p + vec2( px.x, 0.0), lo, hi)).rgb);
    s += diff_yg(texture(u_curr, clamp(uv + vec2(-px.x, 0.0), lo, hi)).rgb, texture(u_prev, clamp(p + vec2(-px.x, 0.0), lo, hi)).rgb);
    s += diff_yg(texture(u_curr, clamp(uv + vec2(0.0,  px.y), lo, hi)).rgb, texture(u_prev, clamp(p + vec2(0.0,  px.y), lo, hi)).rgb);
    s += diff_yg(texture(u_curr, clamp(uv + vec2(0.0, -px.y), lo, hi)).rgb, texture(u_prev, clamp(p + vec2(0.0, -px.y), lo, hi)).rgb);
    return s * 0.166667;
}

vec2 parabolic_refine_fwd(vec2 uv, vec2 best_mv, float e0, vec2 step_px) {
    float ex_m = cost_fwd(uv, best_mv - vec2(step_px.x, 0.0));
    float ex_p = cost_fwd(uv, best_mv + vec2(step_px.x, 0.0));
    float ey_m = cost_fwd(uv, best_mv - vec2(0.0, step_px.y));
    float ey_p = cost_fwd(uv, best_mv + vec2(0.0, step_px.y));
    float dx = clamp((ex_m - ex_p) / (2.0 * max(ex_m - 2.0 * e0 + ex_p, 0.002)), -0.5, 0.5);
    float dy = clamp((ey_m - ey_p) / (2.0 * max(ey_m - 2.0 * e0 + ey_p, 0.002)), -0.5, 0.5);
    return best_mv + vec2(dx, dy) * step_px;
}

vec2 parabolic_refine_bwd(vec2 uv, vec2 best_mv, float e0, vec2 step_px) {
    float ex_m = cost_bwd(uv, best_mv - vec2(step_px.x, 0.0));
    float ex_p = cost_bwd(uv, best_mv + vec2(step_px.x, 0.0));
    float ey_m = cost_bwd(uv, best_mv - vec2(0.0, step_px.y));
    float ey_p = cost_bwd(uv, best_mv + vec2(0.0, step_px.y));
    float dx = clamp((ex_m - ex_p) / (2.0 * max(ex_m - 2.0 * e0 + ex_p, 0.002)), -0.5, 0.5);
    float dy = clamp((ey_m - ey_p) / (2.0 * max(ey_m - 2.0 * e0 + ey_p, 0.002)), -0.5, 0.5);
    return best_mv + vec2(dx, dy) * step_px;
}

void main() {
    const vec2 DIRS[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );
    vec2 px = pc.params.xy;
    bool has_prior = pc.params.z > 0.5;

    // 1. Initialize Forward & Backward predictors (with 5-point spatial candidate propagation!)
    vec2 v_fwd = vec2(0.0);
    vec2 v_bwd = vec2(0.0);
    float e_fwd = cost_fwd(v_uv, vec2(0.0));
    float e_bwd = e_fwd;

    if (has_prior) {
        vec2 cpx = px * 2.0;
        const vec2 POFFS[5] = vec2[](
            vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)
        );
        for (int k = 0; k < 5; k++) {
            vec4 pr = texture(u_prior, clamp(v_uv + POFFS[k] * cpx, vec2(0.002), vec2(0.998)));
            float ef = cost_fwd(v_uv, pr.xy) + 0.003 * length(pr.xy);
            if (ef < e_fwd) { e_fwd = ef; v_fwd = pr.xy; }
            float eb = cost_bwd(v_uv, pr.zw) + 0.003 * length(pr.zw);
            if (eb < e_bwd) { e_bwd = eb; v_bwd = pr.zw; }
        }
    }

    // 2. Multi-ring local search (Coarse L2: +/-3.75 texels = +/-180px on 1080p; L1/L0: +/-1.25 texels refine)
    int rings = has_prior ? 1 : 2;
    for (int r_idx = 0; r_idx < rings; r_idx++) {
        float rad = has_prior ? 1.15 : ((r_idx == 0) ? 2.5 : 1.25);
        vec2 base_f = v_fwd;
        vec2 base_b = v_bwd;
        vec2 r = px * rad;
        for (int i = 0; i < 8; i++) {
            vec2 cf = base_f + DIRS[i] * r;
            float ef = cost_fwd(v_uv, cf) + 0.006 * length(cf);
            if (ef < e_fwd) { e_fwd = ef; v_fwd = cf; }

            vec2 cb = base_b + DIRS[i] * r;
            float eb = cost_bwd(v_uv, cb) + 0.006 * length(cb);
            if (eb < e_bwd) { e_bwd = eb; v_bwd = cb; }
        }
    }

    // 3. Closed-Form Parabolic Sub-Pixel Refinement (zero extra rings!)
    v_fwd = parabolic_refine_fwd(v_uv, v_fwd, e_fwd, px * 0.75);
    v_bwd = parabolic_refine_bwd(v_uv, v_bwd, e_bwd, px * 0.75);

    // Clamp to physical maximum displacement (0.14 UV = ~270px on 1080p)
    v_fwd = clamp(v_fwd, vec2(-0.14), vec2(0.14));
    v_bwd = clamp(v_bwd, vec2(-0.14), vec2(0.14));
    out_fb = vec4(v_fwd, v_bwd);
}
