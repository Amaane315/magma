#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_prev;  // (Y, Cb, Cr, GradMag)
layout(set = 0, binding = 1) uniform sampler2D u_curr;  // (Y, Cb, Cr, GradMag)
layout(set = 0, binding = 2) uniform sampler2D u_prior; // (Fx, Fy, Bx, By) from coarser level

layout(push_constant) uniform FlowPush {
    vec4 params; // 1.0/w, 1.0/h, has_prior (0.0 or 1.0), 0
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 out_fb; // (Fx, Fy, Bx, By) in normalized UV space

// Chroma + Luma + Gradient cost: prevents neon overlays matching skin/dirt
float diff_ycg(vec4 a, vec4 b) {
    return abs(a.r - b.r)
         + 2.2 * (abs(a.g - b.g) + abs(a.b - b.b))
         + 1.2 * abs(a.a - b.a);
}

float cost_fwd(vec2 uv, vec2 mv) {
    vec2 px = pc.params.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 c = uv + mv;
    float s = diff_ycg(texture(u_prev, clamp(uv, lo, hi)), texture(u_curr, clamp(c, lo, hi))) * 2.0;
    s += diff_ycg(texture(u_prev, clamp(uv + vec2( px.x, 0.0), lo, hi)), texture(u_curr, clamp(c + vec2( px.x, 0.0), lo, hi)));
    s += diff_ycg(texture(u_prev, clamp(uv + vec2(-px.x, 0.0), lo, hi)), texture(u_curr, clamp(c + vec2(-px.x, 0.0), lo, hi)));
    s += diff_ycg(texture(u_prev, clamp(uv + vec2(0.0,  px.y), lo, hi)), texture(u_curr, clamp(c + vec2(0.0,  px.y), lo, hi)));
    s += diff_ycg(texture(u_prev, clamp(uv + vec2(0.0, -px.y), lo, hi)), texture(u_curr, clamp(c + vec2(0.0, -px.y), lo, hi)));
    return s * 0.166667;
}

float cost_bwd(vec2 uv, vec2 mv) {
    vec2 px = pc.params.xy;
    vec2 lo = vec2(0.002);
    vec2 hi = vec2(0.998);
    vec2 p = uv + mv;
    float s = diff_ycg(texture(u_curr, clamp(uv, lo, hi)), texture(u_prev, clamp(p, lo, hi))) * 2.0;
    s += diff_ycg(texture(u_curr, clamp(uv + vec2( px.x, 0.0), lo, hi)), texture(u_prev, clamp(p + vec2( px.x, 0.0), lo, hi)));
    s += diff_ycg(texture(u_curr, clamp(uv + vec2(-px.x, 0.0), lo, hi)), texture(u_prev, clamp(p + vec2(-px.x, 0.0), lo, hi)));
    s += diff_ycg(texture(u_curr, clamp(uv + vec2(0.0,  px.y), lo, hi)), texture(u_prev, clamp(p + vec2(0.0,  px.y), lo, hi)));
    s += diff_ycg(texture(u_curr, clamp(uv + vec2(0.0, -px.y), lo, hi)), texture(u_prev, clamp(p + vec2(0.0, -px.y), lo, hi)));
    return s * 0.166667;
}

// Unbiased parabolic sub-pixel refinement (uses strictly UN-regularized e0!)
vec2 parabolic_refine_fwd(vec2 uv, vec2 best_mv, float raw_e0, vec2 step_px) {
    float ex_m = cost_fwd(uv, best_mv - vec2(step_px.x, 0.0));
    float ex_p = cost_fwd(uv, best_mv + vec2(step_px.x, 0.0));
    float ey_m = cost_fwd(uv, best_mv - vec2(0.0, step_px.y));
    float ey_p = cost_fwd(uv, best_mv + vec2(0.0, step_px.y));
    float denom_x = ex_m - 2.0 * raw_e0 + ex_p;
    float denom_y = ey_m - 2.0 * raw_e0 + ey_p;
    float dx = (denom_x > 0.0015) ? clamp((ex_m - ex_p) / (2.0 * denom_x), -0.5, 0.5) : 0.0;
    float dy = (denom_y > 0.0015) ? clamp((ey_m - ey_p) / (2.0 * denom_y), -0.5, 0.5) : 0.0;
    return best_mv + vec2(dx, dy) * step_px;
}

vec2 parabolic_refine_bwd(vec2 uv, vec2 best_mv, float raw_e0, vec2 step_px) {
    float ex_m = cost_bwd(uv, best_mv - vec2(step_px.x, 0.0));
    float ex_p = cost_bwd(uv, best_mv + vec2(step_px.x, 0.0));
    float ey_m = cost_bwd(uv, best_mv - vec2(0.0, step_px.y));
    float ey_p = cost_bwd(uv, best_mv + vec2(0.0, step_px.y));
    float denom_x = ex_m - 2.0 * raw_e0 + ex_p;
    float denom_y = ey_m - 2.0 * raw_e0 + ey_p;
    float dx = (denom_x > 0.0015) ? clamp((ex_m - ex_p) / (2.0 * denom_x), -0.5, 0.5) : 0.0;
    float dy = (denom_y > 0.0015) ? clamp((ey_m - ey_p) / (2.0 * denom_y), -0.5, 0.5) : 0.0;
    return best_mv + vec2(dx, dy) * step_px;
}

void main() {
    const vec2 DIRS[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );
    vec2 px = pc.params.xy;
    bool has_prior = pc.params.z > 0.5;

    float zero_err = cost_fwd(v_uv, vec2(0.0));
    // Only early-out on dead-static L2 macroblocks so smooth moving skin/sky inherits coarse motion at L1/L0!
    if (!has_prior && zero_err < 0.005) {
        out_fb = vec4(0.0);
        return;
    }

    vec2 v_fwd = vec2(0.0);
    vec2 v_bwd = vec2(0.0);
    float e_fwd = zero_err;
    float e_bwd = zero_err;
    float raw_ef = zero_err;
    float raw_eb = zero_err;

    if (has_prior) {
        vec2 cpx = px * 2.0;
        const vec2 POFFS[5] = vec2[](
            vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)
        );
        for (int k = 0; k < 5; k++) {
            vec4 pr = texture(u_prior, clamp(v_uv + POFFS[k] * cpx, vec2(0.002), vec2(0.998)));
            float rf = cost_fwd(v_uv, pr.xy);
            float ef = rf + 0.008 * length(pr.xy);
            if (ef < e_fwd) { e_fwd = ef; raw_ef = rf; v_fwd = pr.xy; }

            float rb = cost_bwd(v_uv, pr.zw);
            float eb = rb + 0.008 * length(pr.zw);
            if (eb < e_bwd) { e_bwd = eb; raw_eb = rb; v_bwd = pr.zw; }
        }
    }

    // 2-ring refinement at EVERY level (L2: 2.2/1.1 coarse; L1/L0: 1.25/0.55 lock)
    for (int r_idx = 0; r_idx < 2; r_idx++) {
        float rad = has_prior
            ? ((r_idx == 0) ? 1.25 : 0.55)
            : ((r_idx == 0) ? 2.2  : 1.1);
        vec2 base_f = v_fwd;
        vec2 base_b = v_bwd;
        vec2 r = px * rad;
        for (int i = 0; i < 8; i++) {
            vec2 cf = base_f + DIRS[i] * r;
            float rf = cost_fwd(v_uv, cf);
            float ef = rf + 0.012 * length(cf);
            if (ef < e_fwd) { e_fwd = ef; raw_ef = rf; v_fwd = cf; }

            vec2 cb = base_b + DIRS[i] * r;
            float rb = cost_bwd(v_uv, cb);
            float eb = rb + 0.012 * length(cb);
            if (eb < e_bwd) { e_bwd = eb; raw_eb = rb; v_bwd = cb; }
        }
    }

    v_fwd = parabolic_refine_fwd(v_uv, v_fwd, raw_ef, px * 0.5);
    v_bwd = parabolic_refine_bwd(v_uv, v_bwd, raw_eb, px * 0.5);

    // Physical motion cap (+/-0.085 UV ~= +/-163px on 1080p)
    v_fwd = clamp(v_fwd, vec2(-0.085), vec2(0.085));
    v_bwd = clamp(v_bwd, vec2(-0.085), vec2(0.085));
    out_fb = vec4(v_fwd, v_bwd);
}
