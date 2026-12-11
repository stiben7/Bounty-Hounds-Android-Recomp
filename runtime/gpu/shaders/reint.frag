#version 450
/* Reinterpret a 16-bit render target as a 32-bit one covering the same
   memory: each 32-bit pixel holds two neighbouring 16-bit pixels
   (low byte first), exactly as the bytes lie in PSP VRAM. */
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) uniform sampler2D u_src;
layout(push_constant) uniform PC { float scale; uint srcfmt; } pc;

uint pack16(vec4 s) {
    if (pc.srcfmt == 0u) return uint(s.r * 31.0 + 0.5) | uint(s.g * 63.0 + 0.5) << 5 | uint(s.b * 31.0 + 0.5) << 11;
    if (pc.srcfmt == 1u) return uint(s.r * 31.0 + 0.5) | uint(s.g * 31.0 + 0.5) << 5 | uint(s.b * 31.0 + 0.5) << 10 | uint(s.a > 0.5) << 15;
    return uint(s.r * 15.0 + 0.5) | uint(s.g * 15.0 + 0.5) << 4 | uint(s.b * 15.0 + 0.5) << 8 | uint(s.a * 15.0 + 0.5) << 12;
}

void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int s = max(int(pc.scale + 0.5), 1);
    int x = p.x / s, sub = p.x % s;
    ivec2 size = textureSize(u_src, 0);
    uint v0 = pack16(texelFetch(u_src, ivec2(min((2 * x) * s + sub, size.x - 1), p.y), 0));
    uint v1 = pack16(texelFetch(u_src, ivec2(min((2 * x + 1) * s + sub, size.x - 1), p.y), 0));
    o_color = vec4(float(v0 & 255u), float(v0 >> 8), float(v1 & 255u), float(v1 >> 8)) / 255.0;
}
