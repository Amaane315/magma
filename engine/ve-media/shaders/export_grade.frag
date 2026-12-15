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
        vec4 rm = texture(u_vfi_res,  nuv); // x=fb_err, y=static_w, z=nn_warp_err, a=mask_p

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
            mediump float m = clamp(rm.a, 0.0, 1.0);

            // Trust metrics: FB consistency (rm.x), NN-grid warp match (rm.z), full-res warp match (warp_err)
            mediump float fb_bad    = smoothstep(0.85, 2.40, rm.x);
            mediump float err_bad   = smoothstep(0.055, 0.16, warp_err);
            mediump float nn_bad    = smoothstep(0.050, 0.14, rm.z);
            mediump float mask_conf = smoothstep(0.18, 0.36, abs(m - 0.5));

            // Only sharpen occlusion mask when the network is genuinely confident which side is unoccluded
            mediump float occ = max(smoothstep(0.035, 0.12, warp_err), smoothstep(0.9, 2.2, rm.x)) * mask_conf;
            mediump float m_eff = mix(m, smoothstep(0.28, 0.72, m), occ);
            mediump float w0 = m_eff * (1.0 - bt);
            mediump float w1 = (1.0 - m_eff) * bt;
            mediump float alpha = w0 / max(w0 + w1, 0.0001);

            mediump float blend_mix = 1.0 - abs(2.0 * alpha - 1.0);
            mediump float warp_sharp = clamp(sharp + 0.08 * blend_mix, 0.0, 0.85);
            mediump vec3 warped;
            if (alpha >= 0.94) {
                warped = sample_prev_sharp_c(p0, uv0, lo, hi, step_uv, warp_sharp);
            } else if (alpha <= 0.06) {
                warped = sample_curr_sharp_c(c1, uv1, lo, hi, step_uv, warp_sharp);
            } else {
                mediump vec3 wp0 = sample_prev_sharp_c(p0, uv0, lo, hi, step_uv, warp_sharp);
                mediump vec3 wp1 = sample_curr_sharp_c(c1, uv1, lo, hi, step_uv, warp_sharp);
                warped = mix(wp1, wp0, alpha);
            }

            // Broken-flow rejection: NEVER stamp a broken warp onto faces, pillar edges, or fast fingers!
            mediump float bad_flow = max(
                fb_bad * smoothstep(0.035, 0.11, warp_err),
                max(err_bad * nn_bad, err_bad * (1.0 - mask_conf))
            );
            // Reject severe FB blowups even on flat gray concrete/skin where warp_err looks small
            bad_flow = max(bad_flow, smoothstep(2.6, 4.8, rm.x));

            if (bad_flow > 0.01) {
                mediump vec3 p_raw = texture(u_prev, sample_uv).rgb;
                mediump vec3 c_raw = texture(u_curr, sample_uv).rgb;
                mediump float raw_diff = dot(abs(p_raw - c_raw), vec3(0.3333));
                // High-contrast moving edge -> crisp nearest real frame (zero ghost/tear); smooth area -> clean mix
                mediump float edge_snap = smoothstep(0.06, 0.18, raw_diff);
                mediump vec3 p_sh = sample_prev_sharp_c(p_raw, sample_uv, lo, hi, step_uv, sharp);
                mediump vec3 c_sh = sample_curr_sharp_c(c_raw, sample_uv, lo, hi, step_uv, sharp);
                mediump vec3 safe_col = mix(mix(p_sh, c_sh, bt), (bt < 0.5) ? p_sh : c_sh, edge_snap);
                col = mix(warped, safe_col, bad_flow);
            } else {
                col = warped;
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
