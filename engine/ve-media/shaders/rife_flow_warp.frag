#version 450
precision highp float;

layout(set = 0, binding = 0) uniform sampler2D u_in0;
layout(set = 0, binding = 1) uniform sampler2D u_in1;
layout(set = 0, binding = 2) uniform sampler2D u_flow; // RGBA16F: (du0, dv0, du1, dv1)
layout(set = 0, binding = 3) uniform sampler2D u_mask; // R8_UNORM: weight for u_in0

layout(push_constant) uniform WarpPush {
    vec4 params; // x: mode (0=in0, 1=in1, 2=flow_warp), y: t, z: scale0 (1.0 or 2*t), w: scale1 (1.0 or 2*(1-t))
} pc;

layout(location = 0) in vec2 v_uv;
layout(location = 0) out mediump vec4 out_color;
layout(location = 1) out mediump float out_y;

mediump float bt709_limited_y(mediump vec3 rgb) {
    return clamp(0.062745 + dot(rgb, vec3(0.182586, 0.614231, 0.062007)), 0.062745, 0.921569);
}

void main() {
    mediump vec3 col;
    if (pc.params.x < 0.5) {
        col = texture(u_in0, v_uv).rgb;
    } else if (pc.params.x < 1.5) {
        col = texture(u_in1, v_uv).rgb;
    } else {
        float t_w = clamp(pc.params.y, 0.0, 1.0);
        float s0 = pc.params.z;
        float s1 = pc.params.w;

        vec2 f_uv = v_uv;
        if (abs(s0 - 1.0) > 0.01) {
            vec4 fl0 = texture(u_flow, v_uv);
            vec2 vel = clamp(fl0.zw - fl0.xy, vec2(-0.25), vec2(0.25));
            f_uv = clamp(v_uv + vel * (0.5 - t_w), vec2(0.001), vec2(0.999));
        }

        vec4 fl = texture(u_flow, f_uv);
        float m = texture(u_mask, f_uv).r;
        vec2 uv0 = clamp(v_uv + fl.xy * s0, vec2(0.0002), vec2(0.9998));
        vec2 uv1 = clamp(v_uv + fl.zw * s1, vec2(0.0002), vec2(0.9998));
        mediump vec3 c0 = texture(u_in0, uv0).rgb;
        mediump vec3 c1 = texture(u_in1, uv1).rgb;

        mediump float blend = m;
        if (abs(s0 - 1.0) > 0.01) {
            float w0 = m * (1.0 - t_w);
            float w1 = (1.0 - m) * t_w;
            blend = w0 / max(w0 + w1, 0.0001);
        }
        col = clamp(mix(c1, c0, blend), 0.0, 1.0);
    }
    out_color = vec4(col, 1.0);
    out_y = bt709_limited_y(col);
}
