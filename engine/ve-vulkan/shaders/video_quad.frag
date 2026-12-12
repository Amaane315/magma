#version 450

layout(set = 0, binding = 0) uniform sampler2D u_video;

layout(push_constant) uniform VideoPush {
    vec4 rect;      // x, y, w, h
    vec4 viewport;  // vw, vh, pre_rot_mode, video_rot_mode (0=0,1=90,2=180,3=270)
    vec4 uv_crop;   // u_scale, v_scale, fit_x, fit_y
    vec4 fx_color;  // exposure, contrast, saturation, vignette
    vec4 fx_geom;   // zoom, tilt_x, corner_radius_px, unused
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

    // Aspect-ratio fit inside 16:9 preview monitor
    suv /= max(pc.uv_crop.zw, vec2(0.01));
    suv += 0.5;

    if (suv.x < 0.0 || suv.x > 1.0 || suv.y < 0.0 || suv.y > 1.0) {
        out_color = vec4(0.03, 0.03, 0.035, mask);
        return;
    }

    // Apply MP4 metadata clockwise rotation (0 / 90 / 180 / 270 deg)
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
    vec3 col = texture(u_video, sample_uv).rgb;

    // Fused Single-Pass Color Grading on live hardware-decoded video
    col *= exp2(pc.fx_color.x * 1.5);
    col = (col - 0.5) * pc.fx_color.y + 0.5;
    float luma = dot(col, vec3(0.2126, 0.7152, 0.0722));
    col = mix(vec3(luma), col, pc.fx_color.z);
    float dist = length(v_uv - 0.5) * 1.414;
    float vig = 1.0 - smoothstep(0.45, 1.15, dist) * pc.fx_color.w;
    col = clamp(col * vig, 0.0, 1.0);

    out_color = vec4(col, mask);
}
