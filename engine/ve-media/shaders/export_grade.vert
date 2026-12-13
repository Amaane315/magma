#version 450

layout(location = 0) out vec2 v_uv;

const vec2 POS[6] = vec2[](
    vec2(-1.0, -1.0), vec2( 1.0, -1.0), vec2( 1.0,  1.0),
    vec2(-1.0, -1.0), vec2( 1.0,  1.0), vec2(-1.0,  1.0)
);
const vec2 UVS[6] = vec2[](
    vec2(0.0, 0.0), vec2(1.0, 0.0), vec2(1.0, 1.0),
    vec2(0.0, 0.0), vec2(1.0, 1.0), vec2(0.0, 1.0)
);

void main() {
    gl_Position = vec4(POS[gl_VertexIndex], 0.0, 1.0);
    v_uv = UVS[gl_VertexIndex];
}
