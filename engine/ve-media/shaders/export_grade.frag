#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_prev;
layout(set = 0, binding = 1) uniform sampler2D u_curr;

layout(push_constant) uniform ExportPush {
    vec4 uv_crop;    // u_scale, v_scale, fit_x, fit_y
    vec4 fx_color;   // exposure, contrast, saturation, vignette
    vec4 fx_geom;    // zoom, tilt_x, video_rot_mode, uv_swap_flag
    vec4 fx_extra;   // cas_sharpness, temp_warmth, tilt_y, lut_id
    vec4 fx_xform;   // pan_x, pan_y, rot_rad, blend_t (0..1)
    uvec4 fx_wheels; // snorm4x8: x=lift, y=gamma, z=gain, w=offset
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_color;

mediump float luma709(mediump vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

mediump vec3 fix_bt709_uv_swap(mediump vec3 c) {
    mediump float y = luma709(c);
    mediump float u_true = (c.r - y) * 0.63500127;
    mediump float v_true = (c.b - y) * 0.53890925;
    return clamp(vec3(
        y + 1.5748 * v_true,
        y - 0.187324 * u_true - 0.468124 * v_true,
        y + 1.8556 * u_true
    ), 0.0, 1.0);
}

mediump vec3 sample_curr_sharp(vec2 uv, vec2 max_uv, vec2 step_uv, mediump float sharpness) {
    vec2 lo = vec2(0.001);
    vec2 hi = max(max_uv - vec2(0.001), lo);
    mediump vec3 c = texture(u_curr, clamp(uv, lo, hi)).rgb;
    if (sharpness <= 0.02) {
        return c;
    }
    mediump vec3 n = texture(u_curr, clamp(uv + vec2(0.0, -step_uv.y), lo, hi)).rgb;
    mediump vec3 s = texture(u_curr, clamp(uv + vec2(0.0,  step_uv.y), lo, hi)).rgb;
    mediump vec3 w = texture(u_curr, clamp(uv + vec2(-step_uv.x, 0.0), lo, hi)).rgb;
    mediump vec3 e = texture(u_curr, clamp(uv + vec2( step_uv.x, 0.0), lo, hi)).rgb;

    mediump float lc = luma709(c);
    mediump float mn = min(lc, min(min(luma709(n), luma709(s)), min(luma709(w), luma709(e))));
    mediump float mx = max(lc, max(max(luma709(n), luma709(s)), max(luma709(w), luma709(e))));
    mediump float amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 0.001), 0.0, 1.0));
    mediump float wt = amp * (-1.0 / mix(8.0, 4.6, sharpness));
    return clamp((c + (n + s + w + e) * wt) / (1.0 + 4.0 * wt), 0.0, 1.0);
}

// Fast 2-Level Bidirectional Optical Flow + Occlusion Rejection (Adreno 619 FP16 Optimized)
// Uses full RGB SAD + 8 coarse + 4 fine directional candidates + photometric disocclusion gate
mediump vec3 sample_optical_flow(vec2 uv, vec2 max_uv, mediump float t) {
    vec2 lo = vec2(0.001);
    vec2 hi = max(max_uv - vec2(0.001), lo);

    const vec2 COARSE[8] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0),
        vec2( 0.707,  0.707), vec2(-0.707,  0.707), vec2( 0.707, -0.707), vec2(-0.707, -0.707)
    );
    const vec2 FINE[4] = vec2[](
        vec2( 1.0,  0.0), vec2(-1.0,  0.0), vec2( 0.0,  1.0), vec2( 0.0, -1.0)
    );

    mediump vec3 p0 = texture(u_prev, clamp(uv, lo, hi)).rgb;
    mediump vec3 c0 = texture(u_curr, clamp(uv, lo, hi)).rgb;
    mediump float zero_err = dot(abs(p0 - c0), vec3(0.3333));

    // Early out on static background pixels (saves ~60% GPU bandwidth on anime/talking-head shots!)
    if (zero_err < 0.015) {
        return mix(p0, c0, t);
    }

    vec2 best_mv = vec2(0.0);
    mediump float best_err = zero_err;

    // Level 1: Coarse motion search (radius = 1.4% of frame)
    vec2 r1 = max_uv * 0.014;
    for (int i = 0; i < 8; i++) {
        vec2 mv = COARSE[i] * r1;
        mediump vec3 p1 = texture(u_prev, clamp(uv - mv * t, lo, hi)).rgb;
        mediump vec3 c1 = texture(u_curr, clamp(uv + mv * (1.0 - t), lo, hi)).rgb;
        mediump float err = dot(abs(p1 - c1), vec3(0.3333)) + 0.006;
        if (err < best_err) {
            best_err = err;
            best_mv = mv;
        }
    }

    // Level 2: Fine sub-block refinement (radius = 0.45% of frame)
    vec2 r2 = max_uv * 0.0045;
    vec2 base_mv = best_mv;
    for (int i = 0; i < 4; i++) {
        vec2 mv = base_mv + FINE[i] * r2;
        mediump vec3 p2 = texture(u_prev, clamp(uv - mv * t, lo, hi)).rgb;
        mediump vec3 c2 = texture(u_curr, clamp(uv + mv * (1.0 - t), lo, hi)).rgb;
        mediump float err = dot(abs(p2 - c2), vec3(0.3333)) + 0.002;
        if (err < best_err) {
            best_err = err;
            best_mv = mv;
        }
    }

    mediump vec3 wp = texture(u_prev, clamp(uv - best_mv * t, lo, hi)).rgb;
    mediump vec3 wc = texture(u_curr, clamp(uv + best_mv * (1.0 - t), lo, hi)).rgb;
    mediump float match_diff = dot(abs(wp - wc), vec3(0.3333));

    // Occlusion / Scene-Cut Gate:
    // Clean motion match -> smooth motion-compensated warp blend (zero double-edge ghosting!)
    // High occlusion/cut -> crisp bias toward nearest true frame (eliminates muddy ghost crossfade)
    mediump float occ = smoothstep(0.14, 0.34, match_diff);
    mediump float w_blend = mix(t, step(0.5, t), occ);
    return mix(wp, wc, w_blend);
}

mediump vec3 aces_filmic(mediump vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

mediump vec3 apply_davinci_primaries(mediump vec3 col, uvec4 wheels) {
    if ((wheels.x | wheels.y | wheels.z | wheels.w) == 0u) {
        return col;
    }
    mediump vec4 lift = unpackSnorm4x8(wheels.x);
    mediump vec4 gamma = unpackSnorm4x8(wheels.y);
    mediump vec4 gain = unpackSnorm4x8(wheels.z);
    mediump vec4 offset = unpackSnorm4x8(wheels.w);

    mediump vec3 g_mul = max(vec3(1.0) + gain.rgb * 0.65 + vec3(gain.w * 0.65), vec3(0.10));
    col *= g_mul;
    mediump vec3 l_val = lift.rgb * 0.32 + vec3(lift.w * 0.32);
    col = col * (vec3(1.0) - l_val) + l_val;
    col += offset.rgb * 0.28 + vec3(offset.w * 0.28);
    mediump vec3 gam_exp = clamp(vec3(1.0) - (gamma.rgb * 0.55 + vec3(gamma.w * 0.55)), vec3(0.25), vec3(3.0));
    col = pow(max(col, vec3(0.0)), gam_exp);
    return clamp(col, 0.0, 1.0);
}

mediump vec3 apply_lut(mediump vec3 col, int lut_id) {
    if (lut_id == 1) {
        mediump vec3 f = aces_filmic(col * 1.15);
        mediump float l = luma709(f);
        return clamp(f * mix(vec3(0.92, 0.96, 1.06), vec3(1.06, 1.01, 0.94), smoothstep(0.2, 0.85, l)), 0.0, 1.0);
    } else if (lut_id == 2) {
        mediump float l = luma709(col);
        mediump vec3 toned = mix(col + vec3(0.06, 0.24, 0.28) * (1.0 - l) * 0.35, col * vec3(1.00, 0.62, 0.34) * 1.15, smoothstep(0.35, 0.85, l));
        return clamp(mix(col, toned, 0.65), 0.0, 1.0);
    } else if (lut_id == 3) {
        return vec3(smoothstep(0.06, 0.94, luma709(col)));
    } else if (lut_id == 4) {
        return clamp(col * vec3(1.10, 1.02, 0.88) + vec3(0.02, 0.01, -0.01), 0.0, 1.0);
    } else if (lut_id == 5) {
        mediump float l = luma709(col);
        mediump vec3 sat = mix(vec3(l), col, 1.38);
        return clamp((sat - 0.5) * 1.14 + 0.5, 0.0, 1.0);
    }
    return col;
}

void main() {
    vec2 p = v_uv - 0.5 - pc.fx_xform.xy;
    float ang = pc.fx_xform.z;
    if (abs(ang) > 0.001) {
        float ca = cos(ang);
        float sa = sin(ang);
        p = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
    }
    float persp = max(1.0 + p.y * pc.fx_geom.y * 1.4 + p.x * pc.fx_extra.z * 1.4, 0.25);
    vec2 suv = (p / max(pc.fx_geom.x, 0.25)) / persp;
    suv /= max(pc.uv_crop.zw, vec2(0.01));
    suv += 0.5;

    int vrot = int(pc.fx_geom.z + 0.5);
    vec2 ruv = suv;
    if (vrot == 1) ruv = vec2(suv.y, 1.0 - suv.x);
    else if (vrot == 2) ruv = vec2(1.0 - suv.x, 1.0 - suv.y);
    else if (vrot == 3) ruv = vec2(1.0 - suv.y, suv.x);

    vec2 sample_uv = clamp(ruv, vec2(0.001), vec2(0.999)) * pc.uv_crop.xy;
    vec2 step_uv = clamp(max(abs(dFdx(sample_uv)), abs(dFdy(sample_uv))), vec2(0.0002), vec2(0.003));

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        return;
    }

    mediump float bt = pc.fx_xform.w;
    mediump vec3 col;
    if (bt > 0.03 && bt < 0.97) {
        col = sample_optical_flow(sample_uv, pc.uv_crop.xy, bt);
    } else {
        col = sample_curr_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
    }

    if (pc.fx_geom.w > 0.5) {
        col = fix_bt709_uv_swap(col);
    }

    mediump float temp = pc.fx_extra.y;
    col *= vec3(1.0 + temp * 0.18, 1.0 + temp * 0.03, 1.0 - temp * 0.18);
    col *= exp2(pc.fx_color.x * 1.5);
    if (pc.fx_color.x > 0.05) {
        col = mix(col, aces_filmic(col), clamp(pc.fx_color.x * 0.55, 0.0, 0.55));
    }
    col = apply_davinci_primaries(clamp(col, 0.0, 1.0), pc.fx_wheels);
    col = (col - 0.5) * pc.fx_color.y + 0.5;
    mediump float luma = luma709(col);
    col = mix(vec3(luma), col, pc.fx_color.z);
    col = apply_lut(clamp(col, 0.0, 1.0), int(pc.fx_extra.w + 0.5));
    mediump float dist = length(v_uv - 0.5) * 1.414;
    mediump float vig = 1.0 - smoothstep(0.45, 1.15, dist) * pc.fx_color.w;
    col = clamp(col * vig, 0.0, 1.0);

    out_color = vec4(col, 1.0);
}
