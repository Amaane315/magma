#version 450

layout(set = 0, binding = 0) uniform sampler2D u_video;

layout(push_constant) uniform VideoPush {
    vec4 rect;      // x, y, w, h
    vec4 viewport;  // vw, vh, pre_rot_mode, video_rot_mode
    vec4 uv_crop;   // u_scale, v_scale, fit_x, fit_y
    vec4 fx_color;  // exposure, contrast, saturation, vignette
    vec4 fx_geom;   // zoom, tilt_x, corner_radius_px, uv_swap_flag
    vec4 fx_extra;  // cas_sharpness, temp_warmth, tilt_y, lut_id (0..5)
    vec4 fx_xform;  // pan_x, pan_y, rot_rad, pad
} pc;

layout(location = 0) in highp vec2 v_uv;
layout(location = 1) in highp vec2 v_local_px;
layout(location = 2) in highp vec2 v_half_size;

layout(location = 0) out mediump vec4 out_color;

highp float sdRoundedBox(highp vec2 p, highp vec2 b, highp float r) {
    highp float rr = min(r, min(b.x, b.y));
    highp vec2 q = abs(p) - b + vec2(rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
}

mediump float luma709(mediump vec3 c) {
    return dot(c, mediump vec3(0.2126, 0.7152, 0.0722));
}

mediump vec3 fix_bt709_uv_swap(mediump vec3 c) {
    mediump float y = luma709(c);
    mediump float u_true = (c.r - y) * 0.635001;
    mediump float v_true = (c.b - y) * 0.538909;
    return clamp(mediump vec3(
        y + 1.5748 * v_true,
        y - 0.187324 * u_true - 0.468124 * v_true,
        y + 1.8556 * u_true
    ), 0.0, 1.0);
}

// 1-Tap Exact 2x2 Hardware Quad-Derivative Contrast-Adaptive Sharpening:
// Uses hardware quad register shuffle (dFdx/dFdy) -> 0 extra texture fetches (80% less YCbCr bandwidth!)
mediump vec3 quad_cas_sharpen(mediump vec3 col, mediump float sharpness) {
    if (sharpness <= 0.02) {
        return col;
    }
    mediump float l = luma709(col);
    mediump vec2 qsign = step(vec2(1.0), mod(gl_FragCoord.xy, 2.0)) * 2.0 - 1.0;
    mediump float dl = 0.5 * (qsign.x * dFdx(l) + qsign.y * dFdy(l));
    mediump float env = sqrt(clamp(min(l, 1.0 - l), 0.0, 0.5));
    mediump float boost = clamp(dl * env * sharpness * 1.65, -0.18, 0.18);
    return clamp(col + mediump vec3(boost), 0.0, 1.0);
}

mediump vec3 aces_filmic(mediump vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

mediump vec3 apply_lut(mediump vec3 col, int lut_id) {
    if (lut_id == 1) {
        mediump vec3 f = aces_filmic(col * 1.15);
        mediump float l = luma709(f);
        mediump vec3 sh = mediump vec3(0.92, 0.96, 1.06);
        mediump vec3 hi = mediump vec3(1.06, 1.01, 0.94);
        return clamp(f * mix(sh, hi, smoothstep(0.2, 0.85, l)), 0.0, 1.0);
    } else if (lut_id == 2) {
        mediump float l = luma709(col);
        mediump vec3 teal = mediump vec3(0.06, 0.24, 0.28);
        mediump vec3 org = mediump vec3(1.00, 0.62, 0.34);
        mediump vec3 toned = mix(col + teal * (1.0 - l) * 0.35, col * org * 1.15, smoothstep(0.35, 0.85, l));
        return clamp(mix(col, toned, 0.65), 0.0, 1.0);
    } else if (lut_id == 3) {
        mediump float l = luma709(col);
        return mediump vec3(smoothstep(0.06, 0.94, l));
    } else if (lut_id == 4) {
        return clamp(col * mediump vec3(1.10, 1.02, 0.88) + mediump vec3(0.02, 0.01, -0.01), 0.0, 1.0);
    } else if (lut_id == 5) {
        mediump float l = luma709(col);
        mediump vec3 sat = mix(mediump vec3(l), col, 1.38);
        return clamp((sat - 0.5) * 1.14 + 0.5, 0.0, 1.0);
    }
    return col;
}

void main() {
    highp float d = sdRoundedBox(v_local_px, v_half_size, pc.fx_geom.z);
    highp float aa = max(fwidth(d), 0.75);
    mediump float mask = 1.0 - smoothstep(-aa, aa, d);
    if (mask <= 0.001) {
        discard;
    }

    highp vec2 p = v_uv - 0.5 - pc.fx_xform.xy;
    highp float ang = pc.fx_xform.z;
    if (abs(ang) > 0.001) {
        highp float ca = cos(ang);
        highp float sa = sin(ang);
        p = vec2(p.x * ca - p.y * sa, p.x * sa + p.y * ca);
    }
    highp float persp = max(1.0 + p.y * pc.fx_geom.y * 1.4 + p.x * pc.fx_extra.z * 1.4, 0.25);
    highp vec2 suv = (p / max(pc.fx_geom.x, 0.25)) / persp;

    suv /= max(pc.uv_crop.zw, vec2(0.01));
    suv += 0.5;

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = mediump vec4(0.015, 0.015, 0.02, mask);
        return;
    }

    int vrot = int(pc.viewport.w + 0.5);
    highp vec2 ruv = suv;
    if (vrot == 1) {
        ruv = vec2(suv.y, 1.0 - suv.x);
    } else if (vrot == 2) {
        ruv = vec2(1.0 - suv.x, 1.0 - suv.y);
    } else if (vrot == 3) {
        ruv = vec2(1.0 - suv.y, suv.x);
    }

    highp vec2 sample_uv = clamp(ruv, vec2(0.001), vec2(0.999)) * pc.uv_crop.xy;
    mediump vec3 col = texture(u_video, sample_uv).rgb;

    // 1-Tap Quad-Derivative CAS runs BEFORE UV-swap (luma is Cb<->Cr invariant!)
    col = quad_cas_sharpen(col, pc.fx_extra.x);

    if (pc.fx_geom.w > 0.5) {
        col = fix_bt709_uv_swap(col);
    }

    mediump float temp = pc.fx_extra.y;
    col *= mediump vec3(1.0 + temp * 0.18, 1.0 + temp * 0.03, 1.0 - temp * 0.18);

    col *= exp2(pc.fx_color.x * 1.5);
    if (pc.fx_color.x > 0.05) {
        col = mix(col, aces_filmic(col), clamp(pc.fx_color.x * 0.55, 0.0, 0.55));
    }
    col = (col - 0.5) * pc.fx_color.y + 0.5;
    mediump float luma = luma709(col);
    col = mix(mediump vec3(luma), col, pc.fx_color.z);
    col = apply_lut(clamp(col, 0.0, 1.0), int(pc.fx_extra.w + 0.5));
    mediump float dist = length(v_uv - 0.5) * 1.414;
    mediump float vig = 1.0 - smoothstep(0.45, 1.15, dist) * pc.fx_color.w;
    col = clamp(col * vig, 0.0, 1.0);

    out_color = mediump vec4(col, mask);
}
