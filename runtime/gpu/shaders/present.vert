#version 450
layout(push_constant) uniform PC { vec4 pos[2]; vec4 uv[2]; } pc;   // 4 corners: xy pairs
layout(location = 0) out vec2 v_uv;
void main() {
    int i = gl_VertexIndex;
    vec4 p = pc.pos[i / 2], t = pc.uv[i / 2];
    gl_Position = vec4((i & 1) == 0 ? p.xy : p.zw, 0.0, 1.0);
    v_uv = (i & 1) == 0 ? t.xy : t.zw;
}
