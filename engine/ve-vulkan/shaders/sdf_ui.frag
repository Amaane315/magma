#version 450

layout(push_constant) uniform PushData {
    vec2 viewport;
    float time_sec;
    float playhead;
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

    // style 1.0 = Live Procedural Video Preview Canvas (scrub-synced 60Hz proof before M3 VPU)
    if (style > 0.5 && style < 1.5) {
        vec2 uv = v_uv;
        float phase = pc.playhead * 6.2831853;
        float wave = sin(uv.x * 9.0 + phase) * cos(uv.y * 5.0 - phase * 0.6);
        float glow = exp(-abs(uv.x - pc.playhead) * 14.0);
        vec3 base = mix(vec3(0.08, 0.04, 0.06), vec3(0.75, 0.22, 0.08), 0.5 + 0.5 * wave);
        // Subtle 16:9 rule-of-thirds grid
        vec2 g = abs(fract(uv * 3.0) - 0.5);
        float grid = 1.0 - smoothstep(0.485, 0.498, max(g.x, g.y));
        base += vec3(1.0, 0.48, 0.16) * glow * 0.45;
        base = mix(base, vec3(0.35, 0.25, 0.22), (1.0 - grid) * 0.22);
        col = vec4(base, 1.0);
    } else if (style > 1.5 && style < 2.5) {
        // style 2.0 = Audio Waveform Clip procedural bar pattern
        float bar = 0.22 + 0.65 * abs(sin(v_uv.x * 48.0 + v_params.w * 7.0) * cos(v_uv.x * 13.0));
        float dist_mid = abs(v_uv.y - 0.5) * 2.0;
        if (dist_mid < bar) {
            col.rgb = mix(col.rgb, vec3(0.32, 0.92, 0.68), 0.78);
        }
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
