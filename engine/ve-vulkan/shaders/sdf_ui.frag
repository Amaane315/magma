#version 450

layout(push_constant) uniform PushData {
    vec2 viewport;
    float time_sec;
    float playhead;
    vec4 fx_color; // x=exposure (-1..1), y=contrast (0.5..2.0), z=sat (0..2), w=vignette (0..1)
    vec4 fx_geom;  // x=zoom (0.5..2.5), y=tilt_x (-0.6..0.6), z=pre_rot_mode, w=playing
} pc;

layout(location = 0) in vec2 v_local_px;
layout(location = 1) in vec2 v_half_size;
layout(location = 2) in vec4 v_color;
layout(location = 3) in vec4 v_border;
layout(location = 4) in vec4 v_params; // radius, border_px, style_id, aux
layout(location = 5) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

float sdRoundedBox(vec2 p, vec2 b, float r) {
    float rr = min(r, min(b.x, b.y));
    vec2 q = abs(p) - b + vec2(rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
}

void main() {
    float d = sdRoundedBox(v_local_px, v_half_size, v_params.x);
    float aa = max(fwidth(d), 0.75);
    float mask = 1.0 - smoothstep(-aa, aa, d);
    if (mask <= 0.001) {
        discard;
    }

    vec4 col = v_color;
    float style = v_params.z;

    if (style > 0.5 && style < 1.5) {
        // style 1.0 = Live 2D/3D + FX Preview Monitor (receives live Inspector sliders!)
        vec2 p = v_uv - 0.5;
        // 3D perspective tilt + zoom
        float tilt = pc.fx_geom.y;
        float persp = max(1.0 + p.y * tilt * 1.4, 0.25);
        vec2 suv = (p / max(pc.fx_geom.x, 0.25)) / persp + 0.5;

        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            // Outside 3D tilted plane = dark studio checkerboard
            vec2 chk = floor(v_uv * vec2(24.0, 14.0));
            float cb = mod(chk.x + chk.y, 2.0);
            col = vec4(vec3(0.05 + cb * 0.03), 1.0);
        } else {
            float phase = pc.playhead * 12.56637;
            float w1 = sin(suv.x * 7.5 + phase) * cos(suv.y * 5.0 - phase * 0.5);
            float w2 = sin((suv.x + suv.y) * 10.0 - phase * 0.8);
            vec3 clip_tint = v_color.rgb;
            vec3 base = mix(vec3(0.06, 0.07, 0.11), clip_tint * 1.25, 0.5 + 0.35 * w1 + 0.15 * w2);

            // Moving playhead energy ribbon + 16:9 safe frame rule-of-thirds
            float sweep = exp(-abs(suv.x - fract(pc.playhead * 3.0)) * 12.0);
            base += vec3(1.0, 0.55, 0.22) * sweep * 0.38;

            vec2 g = abs(fract(suv * 3.0) - 0.5);
            float grid = smoothstep(0.492, 0.499, max(g.x, g.y));
            base = mix(base, vec3(0.95, 0.90, 0.85), grid * 0.16);

            // Fused Single-Pass Color Grading: Exposure -> Contrast -> Saturation -> Vignette
            base *= exp2(pc.fx_color.x * 1.5);
            base = (base - 0.5) * pc.fx_color.y + 0.5;
            float luma = dot(base, vec3(0.2126, 0.7152, 0.0722));
            base = mix(vec3(luma), base, pc.fx_color.z);
            float dist = length(v_uv - 0.5) * 1.414;
            float vig = 1.0 - smoothstep(0.45, 1.15, dist) * pc.fx_color.w;
            base = clamp(base * vig, 0.0, 1.0);

            col = vec4(base, 1.0);
        }
    } else if (style > 1.5 && style < 2.5) {
        // style 2.0 = Audio Track Waveform Clip
        float seed = v_params.w * 3.7;
        float bar = 0.16 + 0.72 * abs(sin(v_uv.x * 58.0 + seed) * cos(v_uv.x * 17.0 - seed * 0.4));
        float mid = abs(v_uv.y - 0.5) * 2.0;
        if (mid < bar) {
            col.rgb = mix(col.rgb, vec3(0.26, 0.92, 0.66), 0.82);
        }
    } else if (style > 2.5 && style < 3.5) {
        // style 3.0 = Video Filmstrip Clip (subtle frame cells + top gloss)
        float frames = max(floor(v_half_size.x / 28.0), 2.0);
        float cell = fract(v_uv.x * frames);
        float sep = smoothstep(0.95, 0.99, cell);
        float gloss = smoothstep(0.32, 0.0, v_uv.y) * 0.14;
        col.rgb = mix(col.rgb + gloss, vec3(0.05, 0.05, 0.06), sep * 0.45);
    } else if (style > 3.5 && style < 4.5) {
        // style 4.0 = FX / 3D Adjustment Layer Clip (diagonal energy stripes)
        float diag = fract((v_uv.x * 8.0 + v_uv.y * 1.6) + v_params.w);
        float stripe = smoothstep(0.75, 0.92, diag);
        col.rgb += vec3(0.18, 0.10, 0.24) * stripe;
    }

    // Crisp anti-aliased SDF border
    float bw = v_params.y;
    if (bw > 0.1 && v_border.a > 0.01) {
        float inner = 1.0 - smoothstep(-aa, aa, d + bw);
        float border_mix = clamp(1.0 - inner, 0.0, 1.0) * v_border.a;
        col.rgb = mix(col.rgb, v_border.rgb, border_mix);
    }

    out_color = vec4(col.rgb, col.a * mask);
}
