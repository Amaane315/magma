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

// Chroma + Luma + Gradient cost: neon green text can NEVER match brown dirt or skin!
float diff_ycg(vec4 a, vec4 b) {
    return abs(a.r - b.r)
         + 2.4 * (abs(a.g - b.g) + abs(a.b - b.b))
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

    float zero_err = cost_fwd(v_uv, vec2(0.0));
    if (zero_err < 0.015) {
        out_fb = vec4(0.0);
        return;
    }

    vec2 v_fwd = vec2(0.0);
    vec2 v_bwd = vec2(0.0);
    float e_fwd = zero_err;
    float e_bwd = zero_err;

    if (has_prior) {
        vec2 cpx = px * 2.0;
        const vec2 POFFS[5] = vec2[](
            vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(-1.0, 0.0), vec2(0.0, 1.0), vec2(0.0, -1.0)
        );
        for (int k = 0; k < 5; k++) {
            vec4 pr = texture(u_prior, clamp(v_uv + POFFS[k] * cpx, vec2(0.002), vec2(0.998)));
            float ef = cost_fwd(v_uv, pr.xy) + 0.015 * length(pr.xy);
            if (ef < e_fwd) { e_fwd = ef; v_fwd = pr.xy; }
            float eb = cost_bwd(v_uv, pr.zw) + 0.015 * length(pr.zw);
            if (eb < e_bwd) { e_bwd = eb; v_bwd = pr.zw; }
        }
    }

    int rings = has_prior ? 1 : 2;
    for (int r_idx = 0; r_idx < rings; r_idx++) {
        float rad = has_prior ? 1.1 : ((r_idx == 0) ? 1.8 : 0.9);
        vec2 base_f = v_fwd;
        vec2 base_b = v_bwd;
        vec2 r = px * rad;
        for (int i = 0; i < 8; i++) {
            vec2 cf = base_f + DIRS[i] * r;
            float ef = cost_fwd(v_uv, cf) + 0.025 * length(cf);
            if (ef < e_fwd) { e_fwd = ef; v_fwd = cf; }

            vec2 cb = base_b + DIRS[i] * r;
            float eb = cost_bwd(v_uv, cb) + 0.025 * length(cb);
            if (eb < e_bwd) { e_bwd = eb; v_bwd = cb; }
        }
    }

    v_fwd = parabolic_refine_fwd(v_uv, v_fwd, e_fwd, px * 0.65);
    v_bwd = parabolic_refine_bwd(v_uv, v_bwd, e_bwd, px * 0.65);

    // Physical 60fps->120fps motion cap (+/-0.055 UV ~= +/-105px on 1080p, stops wild teleport warps!)
    v_fwd = clamp(v_fwd, vec2(-0.055), vec2(0.055));
    v_bwd = clamp(v_bwd, vec2(-0.055), vec2(0.055));
    out_fb = vec4(v_fwd, v_bwd);
}
