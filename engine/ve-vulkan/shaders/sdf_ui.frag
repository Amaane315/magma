#version 450
// Adreno 619 / Apple TBDR Metal Optimization:
// 1. ZERO `discard` -> preserves hardware Early-Z & LRZ culling
// 2. `mediump` (SPIR-V RelaxedPrecision -> Adreno 619 2x FP16 ALU throughput)
// 3. Zero-trig algebraic preview & waveform + built-in 3x5 bitmask studio labels (0 textures!)

precision mediump float;

layout(push_constant) uniform PushData {
    highp vec2 viewport;
    float time_sec;
    float playhead;
    vec4 fx_color; // exposure, contrast, saturation, vignette
    vec4 fx_geom;  // zoom, tilt_x, pre_rot_mode, playing
} pc;

layout(location = 0) in highp vec2 v_local_px;
layout(location = 1) in highp vec2 v_half_size;
layout(location = 2) in vec4 v_color;
layout(location = 3) in vec4 v_border;
layout(location = 4) in vec4 v_params; // radius, border_px, style_id, aux/label_id
layout(location = 5) in vec2 v_uv;

layout(location = 0) out vec4 out_color;

highp float sdRoundedBox(highp vec2 p, highp vec2 b, highp float r) {
    highp float rr = min(r, min(b.x, b.y));
    highp vec2 q = abs(p) - b + vec2(rr);
    return min(max(q.x, q.y), 0.0) + length(max(q, 0.0)) - rr;
}

// Fast branchless triangle wave in [-1, 1] (zero FP32 sin/cos cost!)
float fastWave(float x) {
    float f = fract(x);
    return 1.0 - abs(f * 4.0 - 2.0);
}

// 3x5 bitmask font (15 bits: 5 rows x 3 cols)
uint glyphBits(int ch) {
    if (ch == 1)  return (5u<<12)|(5u<<9)|(5u<<6)|(5u<<3)|2u; // V
    if (ch == 2)  return (2u<<12)|(6u<<9)|(2u<<6)|(2u<<3)|7u; // 1
    if (ch == 3)  return (7u<<12)|(1u<<9)|(7u<<6)|(4u<<3)|7u; // 2
    if (ch == 4)  return (7u<<12)|(1u<<9)|(7u<<6)|(1u<<3)|7u; // 3
    if (ch == 5)  return (2u<<12)|(5u<<9)|(7u<<6)|(5u<<3)|5u; // A
    if (ch == 6)  return (7u<<12)|(4u<<9)|(4u<<6)|(4u<<3)|7u; // C
    if (ch == 7)  return (6u<<12)|(5u<<9)|(5u<<6)|(5u<<3)|6u; // D
    if (ch == 8)  return (7u<<12)|(4u<<9)|(6u<<6)|(4u<<3)|4u; // F
    if (ch == 9)  return (4u<<12)|(4u<<9)|(4u<<6)|(4u<<3)|7u; // L
    if (ch == 10) return (7u<<12)|(2u<<9)|(2u<<6)|(2u<<3)|2u; // T
    if (ch == 11) return (5u<<12)|(5u<<9)|(5u<<6)|(5u<<3)|7u; // U
    if (ch == 12) return (5u<<12)|(5u<<9)|(2u<<6)|(5u<<3)|5u; // X
    return 0u;
}

float drawLabel(int id, vec2 uv) {
    int c0 = 0, c1 = 0, c2 = 0, cnt = 2;
    if (id == 1)      { c0 = 1; c1 = 3; cnt = 2; }          // V2
    else if (id == 2) { c0 = 1; c1 = 2; cnt = 2; }          // V1
    else if (id == 3) { c0 = 8; c1 = 12; cnt = 2; }         // FX
    else if (id == 4) { c0 = 5; c1 = 2; cnt = 2; }          // A1
    else if (id == 5) { c0 = 6; c1 = 11; c2 = 10; cnt = 3; } // CUT
    else if (id == 6) { c0 = 4; c1 = 7; cnt = 2; }          // 3D
    else if (id == 7) { c0 = 9; c1 = 11; c2 = 10; cnt = 3; } // LUT
    else if (id == 8) { c0 = 5; c1 = 11; c2 = 7; cnt = 3; }  // AUD
    else return 0.0;

    // Centered crisp box in [0.18..0.82] x [0.24..0.76]
    vec2 p = (uv - vec2(0.18, 0.24)) / vec2(0.64, 0.52);
    if (p.x < 0.0 || p.x >= 1.0 || p.y < 0.0 || p.y >= 1.0) return 0.0;

    float total_cols = float(cnt * 4 - 1);
    int gx = int(floor(p.x * total_cols));
    int gy = int(floor(p.y * 5.0));
    int char_idx = gx / 4;
    int col = gx - char_idx * 4;
    if (col >= 3 || gy < 0 || gy >= 5) return 0.0;

    int ch = (char_idx == 0) ? c0 : ((char_idx == 1) ? c1 : c2);
    uint bits = glyphBits(ch);
    uint bit_pos = uint((4 - gy) * 3 + (2 - col));
    return float((bits >> bit_pos) & 1u);
}

void main() {
    highp float d = sdRoundedBox(v_local_px, v_half_size, v_params.x);
    // Analytical 1px AA (avoids fwidth derivative stall on simple quads)
    float mask = clamp(0.5 - float(d), 0.0, 1.0);

    vec4 col = v_color;
    int style = int(v_params.z + 0.5);

    if (style == 1) {
        // Live 2D/3D + Single-Pass Color Grading Monitor (100% FP16 algebraic math)
        vec2 p = v_uv - 0.5;
        float persp = max(1.0 + p.y * pc.fx_geom.y * 1.4, 0.25);
        vec2 suv = (p / max(pc.fx_geom.x, 0.25)) / persp + 0.5;

        if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
            vec2 chk = floor(v_uv * vec2(20.0, 12.0));
            float cb = mod(chk.x + chk.y, 2.0);
            col = vec4(vec3(0.05 + cb * 0.025), 1.0);
        } else {
            float w1 = fastWave(suv.x * 1.4 + pc.playhead * 2.0) * fastWave(suv.y * 0.9 - pc.playhead);
            float w2 = fastWave((suv.x + suv.y) * 1.8 - pc.playhead * 1.3);
            vec3 base = mix(vec3(0.06, 0.07, 0.11), v_color.rgb * 1.25, 0.5 + 0.34 * w1 + 0.16 * w2);

            float dx = abs(suv.x - fract(pc.playhead * 3.0));
            float sweep = max(1.0 - dx * 9.0, 0.0);
            base += vec3(1.0, 0.55, 0.22) * (sweep * sweep) * 0.42;

            vec2 g = abs(fract(suv * 3.0) - 0.5);
            float grid = step(0.494, max(g.x, g.y));
            base = mix(base, vec3(0.95, 0.90, 0.85), grid * 0.15);

            // Fused Single-Pass Grading (FP16)
            float exp_gain = max(1.0 + pc.fx_color.x * 1.25, 0.15);
            base *= exp_gain;
            base = (base - 0.5) * pc.fx_color.y + 0.5;
            float luma = dot(base, vec3(0.2126, 0.7152, 0.0722));
            base = mix(vec3(luma), base, pc.fx_color.z);
            float d2 = dot(p, p) * 2.2;
            float vig = clamp(1.0 - max(d2 - 0.18, 0.0) * pc.fx_color.w * 1.35, 0.0, 1.0);
            col = vec4(clamp(base * vig, 0.0, 1.0), 1.0);
        }
    } else if (style == 2) {
        // Fast Algebraic Audio Waveform (0 trig ops)
        float seed = v_params.w * 0.37;
        float bar = 0.16 + 0.72 * abs(fastWave(v_uv.x * 11.0 + seed) * fastWave(v_uv.x * 3.1 - seed));
        float mid = abs(v_uv.y - 0.5) * 2.0;
        float in_wave = step(mid, bar);
        col.rgb = mix(col.rgb, vec3(0.26, 0.92, 0.66), in_wave * 0.82);
    } else if (style == 3) {
        // Video Filmstrip Clip
        float frames = max(floor(float(v_half_size.x) / 28.0), 2.0);
        float sep = step(0.96, fract(v_uv.x * frames));
        float gloss = max(0.30 - v_uv.y, 0.0) * 0.42;
        col.rgb = mix(col.rgb + gloss, vec3(0.05, 0.05, 0.06), sep * 0.45);
    } else if (style == 4) {
        // FX / 3D Adjustment Layer Clip
        float stripe = step(0.80, fract(v_uv.x * 8.0 + v_uv.y * 1.6 + v_params.w));
        col.rgb += vec3(0.18, 0.10, 0.24) * stripe;
    } else if (style == 5) {
        // Labeled Button / Track Header Badge (1-draw-call crisp 3x5 vector-style label)
        float txt = drawLabel(int(v_params.w + 0.5), v_uv);
        col.rgb = mix(col.rgb, vec3(0.98, 0.94, 0.90), txt * 0.95);
    }

    // Crisp SDF border (no discard!)
    float bw = v_params.y;
    if (bw > 0.1 && v_border.a > 0.01) {
        float inner = clamp(0.5 - float(d + bw), 0.0, 1.0);
        float border_mix = (1.0 - inner) * v_border.a;
        col.rgb = mix(col.rgb, v_border.rgb, border_mix);
    }

    out_color = vec4(col.rgb, col.a * mask);
}
