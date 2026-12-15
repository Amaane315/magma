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

mediump vec3 sample_prev_sharp(vec2 uv, vec2 max_uv, vec2 step_uv, mediump float sharpness) {
    vec2 lo = vec2(0.001);
    vec2 hi = max(max_uv - vec2(0.001), lo);
    mediump vec3 c = texture(u_prev, clamp(uv, lo, hi)).rgb;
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

mediump vec3 sample_curr_sharp(vec2 uv, vec2 max_uv, vec2 step_uv, mediump float sharpness) {
    vec2 lo = vec2(0.001);
    vec2 hi = max(max_uv - vec2(0.001), lo);
    mediump vec3 c = texture(u_curr, clamp(uv, lo, hi)).rgb;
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

    vec2 sample_uv = clamp(ruv, vec2(0.001), vec2(0.999)) * pc.uv_crop.xy;
    vec2 step_uv = clamp(max(abs(dFdx(sample_uv)), abs(dFdy(sample_uv))), vec2(0.0002), vec2(0.003));

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = vec4(0.0, 0.0, 0.0, 1.0);
        out_y = 0.062745;
        return;
    }

    mediump float bt = pc.fx_xform.w;
    mediump vec3 col;
    if (bt <= 0.05) {
        col = sample_prev_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
    } else if (bt >= 0.95) {
        col = sample_curr_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
    } else {
        vec2 nuv = clamp(ruv, vec2(0.001), vec2(0.999));
        vec4 fl = texture(u_vfi_flow, nuv);
        vec4 rm = texture(u_vfi_res,  nuv);
        if (rm.a < -0.5) {
            col = (bt < 0.5)
                ? sample_prev_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x)
                : sample_curr_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
        } else {
            vec2 lo = vec2(0.001);
            vec2 hi = max(pc.uv_crop.xy - vec2(0.001), lo);

            // 1. Wide 6px Local Diff + Neural Flow Magnitude Deadzone (no tearing inside smooth moving regions!)
            mediump vec3 p_raw = texture(u_prev, sample_uv).rgb;
            mediump vec3 c_raw = texture(u_curr, sample_uv).rgb;
            mediump float d_c = dot(abs(p_raw - c_raw), vec3(0.3333));
            vec2 d6 = step_uv * 6.0;
            mediump float d_n = dot(abs(texture(u_prev, clamp(sample_uv + vec2(0.0, -d6.y), lo, hi)).rgb
                                      - texture(u_curr, clamp(sample_uv + vec2(0.0, -d6.y), lo, hi)).rgb), vec3(0.3333));
            mediump float d_s = dot(abs(texture(u_prev, clamp(sample_uv + vec2(0.0,  d6.y), lo, hi)).rgb
                                      - texture(u_curr, clamp(sample_uv + vec2(0.0,  d6.y), lo, hi)).rgb), vec3(0.3333));
            mediump float d_w = dot(abs(texture(u_prev, clamp(sample_uv + vec2(-d6.x, 0.0), lo, hi)).rgb
                                      - texture(u_curr, clamp(sample_uv + vec2(-d6.x, 0.0), lo, hi)).rgb), vec3(0.3333));
            mediump float d_e = dot(abs(texture(u_prev, clamp(sample_uv + vec2( d6.x, 0.0), lo, hi)).rgb
                                      - texture(u_curr, clamp(sample_uv + vec2( d6.x, 0.0), lo, hi)).rgb), vec3(0.3333));
            mediump float local_diff = max(d_c, max(max(d_n, d_s), max(d_w, d_e)));

            // Smooth static suppression: kills tiny neural flow jitter (<0.8px) on still skin/chest
            float flow_mag = max(length(fl.xy), length(fl.zw)) * 1080.0;
            mediump float flow_gate = smoothstep(0.55, 1.80, flow_mag);
            mediump float diff_gate = smoothstep(0.008, 0.032, local_diff);
            mediump float active_w = flow_gate * diff_gate;

            if (active_w <= 0.01) {
                // Static pixel: zero warp, zero residual, 100% crisp parity with even frames!
                mediump vec3 p_sh = sample_prev_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
                mediump vec3 c_sh = sample_curr_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
                col = mix(p_sh, c_sh, bt);
            } else {
                vec2 uv0 = clamp((ruv + fl.xy * (2.0 * bt * active_w)) * pc.uv_crop.xy, lo, hi);
                vec2 uv1 = clamp((ruv + fl.zw * (2.0 * (1.0 - bt) * active_w)) * pc.uv_crop.xy, lo, hi);

                // Measure unsharpened warp agreement for occlusion sharpening
                mediump vec3 wp0_u = texture(u_prev, uv0).rgb;
                mediump vec3 wp1_u = texture(u_curr, uv1).rgb;
                mediump float warp_err = dot(abs(wp0_u - wp1_u), vec3(0.3333));

                // +0.16 CAS parity compensates sub-pixel bilinear softness so odd & even frames match!
                mediump float interp_sharp = clamp(pc.fx_extra.x + 0.16, 0.25, 0.80);
                mediump vec3 wp0 = sample_prev_sharp(uv0, pc.uv_crop.xy, step_uv, interp_sharp);
                mediump vec3 wp1 = sample_curr_sharp(uv1, pc.uv_crop.xy, step_uv, interp_sharp);

                // 2. Occlusion-Crisp Mask Sharpening (picks single clean warped frame instead of ghosted blend!)
                mediump float m = clamp(rm.a, 0.0, 1.0);
                mediump float occ_str = smoothstep(0.04, 0.16, warp_err);
                mediump float m_sharp = smoothstep(0.28, 0.72, m);
                mediump float m_eff = mix(m, m_sharp, occ_str);

                mediump float w0 = m_eff * (1.0 - bt);
                mediump float w1 = (1.0 - m_eff) * bt;
                mediump float alpha = w0 / max(w0 + w1, 0.0001);

                // Zero low-res res_rgb addition -> 100% eliminates 60Hz luma/color breathing!
                mediump vec3 warped = mix(wp1, wp0, alpha);

                // 3. Hard outlier snap ONLY on genuine flash/cut/severe mismatch (never ghosted linear blend!)
                if (warp_err > 0.28 && warp_err > d_c + 0.14) {
                    mediump vec3 snap_col = (bt < 0.5)
                        ? sample_prev_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x)
                        : sample_curr_sharp(sample_uv, pc.uv_crop.xy, step_uv, pc.fx_extra.x);
                    mediump float bad = smoothstep(0.28, 0.44, warp_err);
                    col = mix(warped, snap_col, bad);
                } else {
                    col = warped;
                }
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
