#version 450
/* PSP pixel pipeline: texture function, color doubling, fog, alpha test */
layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_c0;
layout(location = 2) in vec3 v_c1;
layout(location = 3) in float v_fog;
layout(location = 4) in vec3 v_vpos;
layout(location = 0) out vec4 o_color;
layout(set = 0, binding = 0) uniform sampler2D u_tex;
layout(set = 0, binding = 1) uniform sampler2D u_clut;
layout(push_constant) uniform PC {
    uint flags;
    float aref;
    float amask;
    uint depal;
    vec4 texenv;
    vec4 fogcolor;
    vec2 uvscale;
    vec2 pad;
    vec4 light;      // relief key light, view space: xyz direction (w 0) or position (w 1)
    vec4 relief;     // x: height of full white in world units, y: strength
} pc;

float luma(vec3 c) { return dot(c, vec3(0.299, 0.587, 0.114)); }

/* Per-pixel relief: texture brightness as a height field, bump-mapped onto the
   triangle without tangents (Mikkelsen, "Bump Mapping Unparametrized Surfaces
   on the GPU"). The game's own lighting stays in the vertex colours; this only
   adds the change in light that the bumps cause. */
float relief_shade(vec3 t) {
    vec2 uv = v_uv * pc.uvscale;
    vec2 du = dFdx(uv), dv = dFdy(uv);
    float h0 = luma(t) * pc.relief.x;
    float hx = luma(texture(u_tex, uv + du).rgb) * pc.relief.x - h0;
    float hy = luma(texture(u_tex, uv + dv).rgb) * pc.relief.x - h0;
    vec3 px = dFdx(v_vpos), py = dFdy(v_vpos);
    vec3 n = normalize(cross(px, py));
    if (dot(n, v_vpos) > 0.0) n = -n;                       // face the camera (at the origin)
    vec3 r1 = cross(py, n), r2 = cross(n, px);
    float det = dot(px, r1);
    if (abs(det) < 1e-12) return 1.0;
    vec3 grad = sign(det) * (hx * r1 + hy * r2);
    vec3 nb = normalize(abs(det) * n - grad);
    vec3 l = pc.light.w > 0.5 ? normalize(pc.light.xyz - v_vpos) : normalize(pc.light.xyz);
    float s = 1.0 + pc.relief.y * (max(dot(nb, l), 0.0) - max(dot(n, l), 0.0));
    return clamp(s, 0.55, 1.45);
}

void main() {
    uint f = pc.flags;
    if ((f & 0x800u) != 0u) { o_color = v_c0; return; }          // clear mode
    vec4 c = v_c0;
    if ((f & 1u) != 0u) {
        vec4 t;
        if ((f & 0x1000u) != 0u) {                 // render target (or its depth) through the CLUT
            vec4 s = texture(u_tex, v_uv * pc.uvscale);
            uint d = pc.depal, sf = (d >> 24) & 3u, v;
            if ((f & 0x2000u) != 0u) v = uint(s.r * 65535.0 + 0.5);
            else if (sf == 0u) v = uint(s.r * 31.0 + 0.5) | uint(s.g * 63.0 + 0.5) << 5 | uint(s.b * 31.0 + 0.5) << 11;
            else if (sf == 1u) v = uint(s.r * 31.0 + 0.5) | uint(s.g * 31.0 + 0.5) << 5 | uint(s.b * 31.0 + 0.5) << 10 | uint(s.a > 0.5) << 15;
            else if (sf == 2u) v = uint(s.r * 15.0 + 0.5) | uint(s.g * 15.0 + 0.5) << 4 | uint(s.b * 15.0 + 0.5) << 8 | uint(s.a * 15.0 + 0.5) << 12;
            else v = uint(s.r * 255.0 + 0.5) | uint(s.g * 255.0 + 0.5) << 8 | uint(s.b * 255.0 + 0.5) << 16 | uint(s.a * 255.0 + 0.5) << 24;
            uint idx = ((v >> (d & 31u)) & ((d >> 8) & 255u)) | (((d >> 16) & 31u) << 4);
            idx &= ((d >> 26) & 1u) != 0u ? 255u : 511u;
            t = texelFetch(u_clut, ivec2(int(idx), 0), 0);
        } else {
            t = texture(u_tex, v_uv * pc.uvscale);
            if ((f & 0x4000u) != 0u) t.rgb *= t.a;                              // upscaled, no alpha blend
        }
        float shade = (f & 0x10000u) != 0u ? relief_shade(t.rgb) : 1.0;
        bool ta = (f & 0x10u) != 0u;
        if (!ta) t.a = 1.0;
        uint fn = (f >> 1) & 7u;
        if (fn == 0u) c = vec4(c.rgb * t.rgb, ta ? c.a * t.a : c.a);                 // modulate
        else if (fn == 1u) c = vec4(mix(c.rgb, t.rgb, t.a), c.a);                    // decal
        else if (fn == 2u) c = vec4(mix(c.rgb, pc.texenv.rgb, t.rgb), c.a * t.a);    // blend
        else if (fn == 3u) c = vec4(t.rgb, ta ? t.a : c.a);                          // replace
        else c = vec4(c.rgb + t.rgb, c.a * t.a);                                     // add
        c.rgb *= shade;
    }
    c.rgb += v_c1;
    if ((f & 0x20u) != 0u) c.rgb *= 2.0;
    c = clamp(c, 0.0, 1.0);
    if ((f & 0x40u) != 0u) c.rgb = mix(pc.fogcolor.rgb, c.rgb, clamp(v_fog, 0.0, 1.0));
    if ((f & 0x80u) != 0u) {
        uint a = uint(c.a * 255.0 + 0.5) & uint(pc.amask), r = uint(pc.aref) & uint(pc.amask);
        if ((f & 0x8000u) != 0u) r = max(r, 128u);                             // upscaled soft edges: test at the middle
        uint fn = (f >> 8) & 7u;
        bool pass = fn == 1u || (fn == 2u && a == r) || (fn == 3u && a != r) || (fn == 4u && a < r) ||
                    (fn == 5u && a <= r) || (fn == 6u && a > r) || (fn == 7u && a >= r);
        if (!pass) discard;
    }
    o_color = c;
}
