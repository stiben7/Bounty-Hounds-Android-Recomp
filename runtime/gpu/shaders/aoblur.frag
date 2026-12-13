#version 450
// 4x4 average of the half-resolution occlusion, multiplied into the frame
// (the pipeline blends with dst * src).
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) uniform sampler2D u_ao;
layout(push_constant) uniform PC {
    vec4 k;     // target width, target height, AO image width, AO image height
    vec4 a;     // 0, 0, AO area width, AO area height
    vec4 s;
} pc;
void main() {
    vec2 t = gl_FragCoord.xy / pc.k.xy * pc.a.zw;          // AO texel coordinates
    vec2 lo = vec2(1.0), hi = pc.a.zw - 1.0, inv = 1.0 / pc.k.zw;
    float ao = texture(u_ao, clamp(t + vec2(-1.0, -1.0), lo, hi) * inv).r
             + texture(u_ao, clamp(t + vec2( 1.0, -1.0), lo, hi) * inv).r
             + texture(u_ao, clamp(t + vec2(-1.0,  1.0), lo, hi) * inv).r
             + texture(u_ao, clamp(t + vec2( 1.0,  1.0), lo, hi) * inv).r;
    ao *= 0.25;
    o_color = vec4(ao, ao, ao, 1.0);
}
