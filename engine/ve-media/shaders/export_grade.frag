#version 450
precision highp float;
precision mediump int;

layout(set = 0, binding = 0) uniform sampler2D u_prev;
layout(set = 0, binding = 1) uniform sampler2D u_curr;
layout(set = 0, binding = 2) uniform sampler2D u_vfi_flow;
layout(set = 0, binding = 3) uniform sampler2D u_vfi_res;

layout(push_constant) uniform ExportPush {
    vec4 uv_crop;
    vec4 fx_color;
    vec4 fx_geom;
    vec4 fx_extra;
    vec4 fx_xform;
    uvec4 fx_wheels;
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_color;
layout(location = 1) out mediump float out_y;

mediump float luma709(mediump vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

mediump float bt709_limited_y(mediump vec3 rgb) {
    return clamp(0.062745 + dot(rgb, vec3(0.182586, 0.614231, 0.062007)), 0.062745, 0.921569);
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

mediump vec3 cas_filter(mediump vec3 c, mediump vec3 n, mediump vec3 s, mediump vec3 w, mediump vec3 e, mediump float sharpness) {
    mediump float lc = luma709(c);
    mediump float mn = min(lc, min(min(luma709(n), luma709(s)), min(luma709(w), luma709(e))));
    mediump float mx = max(lc, max(max(luma709(n), luma709(s)), max(luma709(w), luma709(e))));
    mediump float amp = sqrt(clamp(min(mn, 1.0 - mx) / max(mx, 0.001), 0.0, 1.0));
    mediump float wt = amp * (-1.0 / mix(8.0, 4.4, sharpness));
    return clamp((c + (n + s + w + e) * wt) / (1.0 + 4.0 * wt), 0.0, 1.0);
}

mediump vec3 sample_prev_sharp_c(mediump vec3 c, vec2 uv, vec2 lo, vec2 hi, vec2 step_uv, mediump float sharpness) {
    if (sharpness <= 0.02) return c;
    return cas_filter(
        c,
        texture(u_prev, clamp(uv + vec2(0.0, -step_uv.y), lo, hi)).rgb,
        texture(u_prev, clamp(uv + vec2(0.0,  step_uv.y), lo, hi)).rgb,
        texture(u_prev, clamp(uv + vec2(-step_uv.x, 0.0), lo, hi)).rgb,
        texture(u_prev, clamp(uv + vec2( step_uv.x, 0.0), lo, hi)).rgb,
        sharpness
    );
}

mediump vec3 sample_curr_sharp_c(mediump vec3 c, vec2 uv, vec2 lo, vec2 hi, vec2 step_uv, mediump float sharpness) {
    if (sharpness <= 0.02) return c;
    return cas_filter(
        c,
        texture(u_curr, clamp(uv + vec2(0.0, -step_uv.y), lo, hi)).rgb,
        texture(u_curr, clamp(uv + vec2(0.0,  step_uv.y), lo, hi)).rgb,
        texture(u_curr, clamp(uv + vec2(-step_uv.x, 0.0), lo, hi)).rgb,
        texture(u_curr, clamp(uv + vec2( step_uv.x, 0.0), lo, hi)).rgb,
        sharpness
    );
}

mediump vec3 aces_filmic(mediump vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

mediump vec3 apply_davinci_primaries(mediump vec3 col, uvec4 wheels) {
    if ((wheels.x | wheels.y | wheels.z | wheels.w) == 0u) return col;
    mediump vec4 lift = unpackSnorm4x8(wheels.x);
    mediump vec4 gamma = unpackSnorm4x8(wheels.y);
    mediump vec4 gain = unpackSnorm4x8(wheels.z);
    mediump vec4 offset = unpackSnorm4x8(wheels.w);

    col *= max(vec3(1.0) + gain.rgb * 0.65 + vec3(gain.w * 0.65), vec3(0.10));
    mediump vec3 l_val = lift.rgb * 0.32 + vec3(lift.w * 0.32);
    col = col * (vec3(1.0) - l_val) + l_val;
    col += offset.rgb * 0.28 + vec3(offset.w * 0.28);
    mediump vec3 gam_exp = clamp(vec3(1.0) - (gamma.rgb * 0.55 + vec3(gamma.w * 0.55)), vec3(0.25), vec3(3.0));
    return clamp(pow(max(col, vec3(0.0001)), gam_exp), 0.0, 1.0);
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

    vec2 lo = vec2(0.001);
    vec2 hi = max(pc.uv_crop.xy - vec2(0.001), lo);
    vec2 sample_uv = clamp(ruv * pc.uv_crop.xy, lo, hi);
    vec2 step_uv = clamp(max(abs(dFdx(sample_uv)), abs(dFdy(sample_uv))), vec2(0.0002), vec2(0.003));

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        out_y = 0.062745;
        return;
    }

    mediump float sharp = pc.fx_extra.x;
    mediump float bt = pc.fx_xform.w;
    mediump vec3 col;

    if (bt <= 0.05) {
        mediump vec3 c = texture(u_prev, sample_uv).rgb;
        col = sample_prev_sharp_c(c, sample_uv, lo, hi, step_uv, sharp);
    } else if (bt >= 0.95) {
        mediump vec3 c = texture(u_curr, sample_uv).rgb;
        col = sample_curr_sharp_c(c, sample_uv, lo, hi, step_uv, sharp);
    } else {
        vec2 nuv = clamp(ruv, vec2(0.001), vec2(0.999));
        vec4 fl = texture(u_vfi_flow, nuv);
        vec2 nuv_t = nuv;
        // 1. Midpoint-to-bt flow advection (fixes 30fps->120fps bt=0.25 & 0.75 moving-edge shift!)
        if (abs(bt - 0.5) > 0.05) {
            vec2 vel = fl.zw - fl.xy;
            nuv_t = clamp(nuv + vel * (0.5 - bt), vec2(0.001), vec2(0.999));
            fl = texture(u_vfi_flow, nuv_t);
        }
        vec4 rm = texture(u_vfi_res, nuv_t); // x=fb_err, y=static_w, z=nn_warp_err, a=mask_p

        if (rm.a < -0.5) {
            if (bt < 0.5) {
                col = sample_prev_sharp_c(texture(u_prev, sample_uv).rgb, sample_uv, lo, hi, step_uv, sharp);
            } else {
                col = sample_curr_sharp_c(texture(u_curr, sample_uv).rgb, sample_uv, lo, hi, step_uv, sharp);
            }
        } else if (rm.y > 0.97) {
            mediump vec3 pc0 = texture(u_prev, sample_uv).rgb;
            mediump vec3 cc0 = texture(u_curr, sample_uv).rgb;
            if (dot(abs(pc0 - cc0), vec3(0.3333)) < 0.010) {
                col = sample_prev_sharp_c(pc0, sample_uv, lo, hi, step_uv, sharp);
            } else {
                mediump vec3 p_sh = sample_prev_sharp_c(pc0, sample_uv, lo, hi, step_uv, sharp);
                mediump vec3 c_sh = sample_curr_sharp_c(cc0, sample_uv, lo, hi, step_uv, sharp);
                col = mix(p_sh, c_sh, bt);
            }
        } else {
            vec2 uv0 = clamp((ruv + fl.xy * (2.0 * bt)) * pc.uv_crop.xy, lo, hi);
            vec2 uv1 = clamp((ruv + fl.zw * (2.0 * (1.0 - bt))) * pc.uv_crop.xy, lo, hi);

            mediump vec3 p0 = texture(u_prev, uv0).rgb;
            mediump vec3 c1 = texture(u_curr, uv1).rgb;
            mediump float warp_err = dot(abs(p0 - c1), vec3(0.3333));

            // 2. Full-Res 2-Stage Micro-Flow Lock (snaps 1-3px coarse NN flow errors -> kills 480p double-edge smear!)
            if (warp_err > 0.025 && warp_err < 0.28) {
                const vec2 D4[4] = vec2[](
                    vec2( 1.0,  0.0), vec2(-1.0,  0.0),
                    vec2( 0.0,  1.0), vec2( 0.0, -1.0)
                );
                mediump float init_err = warp_err;
                mediump float best_e = warp_err;
                vec2 best_u0 = uv0;
                vec2 best_u1 = uv1;
                mediump vec3 best_p0 = p0;
                mediump vec3 best_c1 = c1;

                vec2 ms1 = step_uv * 2.5;
                for (int k = 0; k < 4; k++) {
                    vec2 d = D4[k] * ms1;
                    vec2 cu0 = clamp(uv0 - d * bt, lo, hi);
                    vec2 cu1 = clamp(uv1 + d * (1.0 - bt), lo, hi);
                    mediump vec3 tp = texture(u_prev, cu0).rgb;
                    mediump vec3 tc = texture(u_curr, cu1).rgb;
                    mediump float e = dot(abs(tp - tc), vec3(0.3333));
                    if (e < best_e) { best_e = e; best_u0 = cu0; best_u1 = cu1; best_p0 = tp; best_c1 = tc; }
                }
                vec2 base_u0 = best_u0;
                vec2 base_u1 = best_u1;
                vec2 ms2 = step_uv * 1.0;
                for (int k = 0; k < 4; k++) {
                    vec2 d = D4[k] * ms2;
                    vec2 cu0 = clamp(base_u0 - d * bt, lo, hi);
                    vec2 cu1 = clamp(base_u1 + d * (1.0 - bt), lo, hi);
                    mediump vec3 tp = texture(u_prev, cu0).rgb;
                    mediump vec3 tc = texture(u_curr, cu1).rgb;
                    mediump float e = dot(abs(tp - tc), vec3(0.3333));
                    if (e < best_e) { best_e = e; best_u0 = cu0; best_u1 = cu1; best_p0 = tp; best_c1 = tc; }
                }
                // Accept micro-lock ONLY on decisive >=22% error reduction (prevents flat-skin noise chasing!)
                if (best_e < init_err * 0.78) {
                    uv0 = best_u0; uv1 = best_u1; p0 = best_p0; c1 = best_c1; warp_err = best_e;
                }
            }

            // 3. Decisive Occlusion Selection (breaks m~=0.5 ghost tie using temporal proximity!)
            mediump float occ = max(smoothstep(0.035, 0.13, warp_err), smoothstep(1.0, 2.5, rm.x));
            mediump float m = clamp(rm.a, 0.0, 1.0);
            mediump float temporal_tie = (bt < 0.5) ? 0.20 : -0.20;
            mediump float m_biased = clamp(m + temporal_tie * occ, 0.0, 1.0);
            mediump float m_eff = mix(m, smoothstep(0.32, 0.68, m_biased), occ);

            mediump float w0 = m_eff * (1.0 - bt);
            mediump float w1 = (1.0 - m_eff) * bt;
            mediump float alpha = w0 / max(w0 + w1, 0.0001);

            // Blend-proportional CAS parity (0 boost on single-frame picks, +0.08 on 50/50 bilinear blend -> zero shimmer!)
            mediump float blend_mix = 1.0 - abs(2.0 * alpha - 1.0);
            mediump float warp_sharp = clamp(sharp + 0.08 * blend_mix, 0.0, 0.85);
            if (alpha >= 0.94) {
                col = sample_prev_sharp_c(p0, uv0, lo, hi, step_uv, warp_sharp);
            } else if (alpha <= 0.06) {
                col = sample_curr_sharp_c(c1, uv1, lo, hi, step_uv, warp_sharp);
            } else {
                mediump vec3 wp0 = sample_prev_sharp_c(p0, uv0, lo, hi, step_uv, warp_sharp);
                mediump vec3 wp1 = sample_curr_sharp_c(c1, uv1, lo, hi, step_uv, warp_sharp);
                col = mix(wp1, wp0, alpha);
            }

            if (warp_err > 0.28 && rm.z > 0.15) {
                mediump vec3 snap = (bt < 0.5)
                    ? sample_prev_sharp_c(texture(u_prev, sample_uv).rgb, sample_uv, lo, hi, step_uv, sharp)
                    : sample_curr_sharp_c(texture(u_curr, sample_uv).rgb, sample_uv, lo, hi, step_uv, sharp);
                col = mix(col, snap, smoothstep(0.28, 0.42, warp_err));
            }
        }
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
    out_y = bt709_limited_y(col);
}
