#version 450
layout(location = 0) in vec4 a_pos;
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_c0;
layout(location = 3) in vec4 a_c1;
layout(location = 4) in float a_fog;
layout(location = 5) in vec3 a_vpos;
layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_c0;
layout(location = 2) out vec3 v_c1;
layout(location = 3) out float v_fog;
layout(location = 4) out vec3 v_vpos;
void main() {
    gl_Position = a_pos;
    gl_PointSize = 1.0;
    v_uv = a_uv;
    v_c0 = a_c0;
    v_c1 = a_c1.rgb;
    v_fog = a_fog;
    v_vpos = a_vpos;
}
