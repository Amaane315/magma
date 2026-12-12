#version 450

layout(set = 0, binding = 0) uniform sampler2D u_video;

layout(push_constant) uniform VideoPush {
    vec4 rect;      // x, y, w, h
    vec4 viewport;  // vw, vh, pre_rot_mode, video_rot_mode (0=0,1=90,2=180,3=270)
    vec4 uv_crop;   // u_scale, v_scale, fit_x, fit_y
    vec4 fx_color;  // exposure, contrast, saturation, vignette
    vec4 fx_geom;   // zoom, tilt_x, corner_radius_px, uv_swap_flag (1.0 = fix NV21/NV12 Cb<->Cr swap)
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec2 v_local_px;
layout(location = 2) in vec2 v_half_size;

layout(location = 0) out vec4 out_color;

float sdRoundedBox(vec2 p, vec2 b, float r) {
    float rr = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + vec2(rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
}

// BT.709 Luma (mathematically invariant under Cb<->Cr swap)
float luma709(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

// Exact BT.709 Cb<->Cr un-swap in RGB space (applied ONCE after linear CAS sharpening)
vec3 fix_bt709_uv_swap(vec3 c) {
    float y = luma709(c);
    float u_true = (c.r - y) * 0.63500127;
    float v_true = (c.b - y) * 0.53890925;
    float r = y + 1.5748 * v_true;
    float g = y - 0.187324 * u_true - 0.468124 * v_true;
    float b = y + 1.8556 * u_true;
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

// AMD FidelityFX CAS (5-tap contrast adaptive sharpening — Lou Kramer, GDC 2019)
vec3 sample_cas(vec2 uv, vec2 max_uv, float sharpness) {
    vec2 step_uv = clamp(max(abs(dFdx(uv)), abs(dFdy(uv))), vec2(0.00025), vec2(0.0035));
    vec2 lo = vec2(0.001);
    vec2 hi = max(max_uv - vec2(0.001), lo);

    vec3 c = texture(u_video, clamp(uv, lo, hi)).rgb;
    vec3 n = texture(u_video, clamp(uv + vec2(0.0, -step_uv.y), lo, hi)).rgb;
    vec3 s = texture(u_video, clamp(uv + vec2(0.0,  step_uv.y), lo, hi)).rgb;
    vec3 w = texture(u_video, clamp(uv + vec2(-step_uv.x, 0.0), lo, hi)).rgb;
    vec3 e = texture(u_video, clamp(uv + vec2( step_uv.x, 0.0), lo, hi)).rgb;

    float lc = luma709(c);
    float ln = luma709(n);
    float ls = luma709(s);
    float lw = luma709(w);
    float le = luma709(e);

    float mn = min(lc, min(min(ln, ls), min(lw, le)));
    float mx = max(lc, max(max(ln, ls), max(lw, le)));
    float amp = clamp(min(mn, 1.0 - mx) / max(mx, 0.001), 0.0, 1.0);
    amp = sqrt(amp);

    float peak = -1.0 / mix(8.0, 5.0, sharpness);
    float wt = amp * peak;
    float inv = 1.0 / (1.0 + 4.0 * wt);
    return clamp((c + (n + s + w + e) * wt) * inv, 0.0, 1.0);
}

// Narkowicz (2015) ACES Filmic highlight rolloff (blended subtly when exposure > 0)
vec3 aces_filmic(vec3 x) {
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0);
}

void main() {
    float d = sdRoundedBox(v_local_px, v_half_size, pc.fx_geom.z);
    float aa = max(fwidth(d), 0.75);
    float mask = 1.0 - smoothstep(-aa, aa, d);
    if (mask <= 0.001) {
        discard;
    }

    vec2 p = v_uv - 0.5;
    float tilt = pc.fx_geom.y;
    float persp = max(1.0 + p.y * tilt * 1.4, 0.25);
    vec2 suv = (p / max(pc.fx_geom.x, 0.25)) / persp;

    suv /= max(pc.uv_crop.zw, vec2(0.01));
    suv += 0.5;

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = vec4(0.02, 0.02, 0.025, mask);
        return;
    }

    int vrot = int(pc.viewport.w + 0.5);
    vec2 ruv = suv;
    if (vrot == 1) {
        ruv = vec2(suv.y, 1.0 - suv.x);
    } else if (vrot == 2) {
        ruv = vec2(1.0 - suv.x, 1.0 - suv.y);
    } else if (vrot == 3) {
        ruv = vec2(1.0 - suv.y, suv.x);
    }

    vec2 sample_uv = clamp(ruv, vec2(0.001), vec2(0.999)) * pc.uv_crop.xy;
    vec3 col = sample_cas(sample_uv, pc.uv_crop.xy, 0.35);

    if (pc.fx_geom.w > 0.5) {
        col = fix_bt709_uv_swap(col);
    }

    // Fused Single-Pass ASC-CDL Color Grading + ACES Highlight Protection
    float exp_gain = exp2(pc.fx_color.x * 1.5);
    col *= exp_gain;
    if (pc.fx_color.x > 0.05) {
        col = mix(col, aces_filmic(col), clamp(pc.fx_color.x * 0.6, 0.0, 0.6));
    }
    col = (col - 0.5) * pc.fx_color.y + 0.5;
    float luma = luma709(col);
    col = mix(vec3(luma), col, pc.fx_color.z);
    float dist = length(v_uv - 0.5) * 1.414;
    float vig = 1.0 - smoothstep(0.45, 1.15, dist) * pc.fx_color.w;
    col = clamp(col * vig, 0.0, 1.0);

    out_color = vec4(col, mask);
}
