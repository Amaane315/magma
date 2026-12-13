#version 450
precision mediump float;
precision mediump int;

layout(push_constant) uniform PushData {
    highp vec2 viewport;
    float time_sec;
    float playhead;
    vec4 fx_color;
    vec4 fx_geom;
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
    highp float m = max(q.x, q.y);
    if (m <= 0.0) {
        return m - rr;
    }
    return length(max(q, 0.0)) - rr;
}

float fastWave(float x) {
    float f = fract(x);
    return 1.0 - abs(f * 4.0 - 2.0);
}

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
    if (id == 1)      { c0 = 1; c1 = 3; cnt = 2; }
    else if (id == 2) { c0 = 1; c1 = 2; cnt = 2; }
    else if (id == 3) { c0 = 8; c1 = 12; cnt = 2; }
    else if (id == 4) { c0 = 5; c1 = 2; cnt = 2; }
    else if (id == 5) { c0 = 6; c1 = 11; c2 = 10; cnt = 3; }
    else if (id == 6) { c0 = 4; c1 = 7; cnt = 2; }
    else if (id == 7) { c0 = 9; c1 = 11; c2 = 10; cnt = 3; }
    else if (id == 8) { c0 = 5; c1 = 11; c2 = 7; cnt = 3; }
    else return 0.0;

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
    float mask = clamp(0.5 - float(d), 0.0, 1.0);

    vec4 col = v_color;
    int style = int(v_params.z + 0.5);

    if (style == 2) {
        float seed = v_params.w * 0.37;
        float bar = 0.16 + 0.72 * abs(fastWave(v_uv.x * 11.0 + seed) * fastWave(v_uv.x * 3.1 - seed));
        float mid = abs(v_uv.y - 0.5) * 2.0;
        col.rgb = mix(col.rgb, vec3(0.26, 0.92, 0.66), step(mid, bar) * 0.82);
    } else if (style == 3) {
        float frames = max(floor(float(v_half_size.x) / 28.0), 2.0);
        float sep = step(0.96, fract(v_uv.x * frames));
        float gloss = max(0.30 - v_uv.y, 0.0) * 0.42;
        col.rgb = mix(col.rgb + gloss, vec3(0.05, 0.05, 0.06), sep * 0.45);
    } else if (style == 4) {
        float stripe = step(0.80, fract(v_uv.x * 8.0 + v_uv.y * 1.6 + v_params.w));
        col.rgb += vec3(0.18, 0.10, 0.24) * stripe;
    } else if (style == 5) {
        float txt = drawLabel(int(v_params.w + 0.5), v_uv);
        col.rgb = mix(col.rgb, vec3(0.98, 0.94, 0.90), txt * 0.95);
    }

    float bw = v_params.y;
    if (bw > 0.1 && v_border.a > 0.01) {
        float inner = clamp(0.5 - float(d + bw), 0.0, 1.0);
        col.rgb = mix(col.rgb, v_border.rgb, (1.0 - inner) * v_border.a);
    }

    out_color = vec4(col.rgb, col.a * mask);
}
