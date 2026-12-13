#version 450
// Ambient occlusion estimate from the depth buffer, at half resolution.
// Depth d maps to view z as z = k1 / (d - k0); screen x = ax + sx * x / z.
layout(location = 0) out vec4 o_ao;
layout(set = 0, binding = 0) uniform sampler2D u_depth;
layout(push_constant) uniform PC {
    vec4 k;     // k0, k1, ax, sx
    vec4 a;     // ay, sy, output width, output height
    vec4 s;     // radius (view units), strength, fade-out distance, 0
} pc;

vec3 vpos(vec2 uv) {
    float d = textureLod(u_depth, uv, 0.0).r;
    float z = pc.k.y / (d - pc.k.x);
    vec2 n = uv * 2.0 - 1.0;
    return vec3((n.x - pc.k.z) / pc.k.w * z, (n.y - pc.a.x) / pc.a.y * z, z);
}

void main() {
    vec2 res = pc.a.zw;
    vec2 uv = gl_FragCoord.xy / res;
    vec3 p = vpos(uv);
    float L = abs(p.z);
    if (!(L > 0.05 && L < pc.s.z)) { o_ao = vec4(1.0); return; }
    // normal from the neighbours on the flatter side (no smearing over edges)
    vec2 px = 1.0 / res;
    vec3 pr = vpos(uv + vec2(px.x, 0.0)), pl = vpos(uv - vec2(px.x, 0.0));
    vec3 pu = vpos(uv + vec2(0.0, px.y)), pd = vpos(uv - vec2(0.0, px.y));
    vec3 dx = abs(pr.z - p.z) < abs(p.z - pl.z) ? pr - p : p - pl;
    vec3 dy = abs(pu.z - p.z) < abs(p.z - pd.z) ? pu - p : p - pd;
    vec3 n = normalize(cross(dx, dy));
    if (dot(n, -p) < 0.0) n = -n;
    float R = pc.s.x;
    vec2 rs = min(0.5 * abs(vec2(pc.k.w, pc.a.y)) * R / L, vec2(0.12));
    if (rs.x * res.x < 1.5) { o_ao = vec4(1.0); return; }
    // 4x4 pattern of rotations; the composite pass averages 4x4, which cancels it
    ivec2 q = ivec2(gl_FragCoord.xy) & 3;
    float rot = (float(q.x + 4 * q.y) + 0.5) / 16.0 * 6.2831853;
    float occ = 0.0;
    const int N = 12;
    for (int i = 0; i < N; i++) {
        float t = (float(i) + 0.5) / float(N);
        float ang = rot + float(i) * 2.39996323;
        vec3 v = vpos(uv + vec2(cos(ang), sin(ang)) * sqrt(t) * rs) - p;
        float vv = dot(v, v);
        occ += max(0.0, dot(v, n) * inversesqrt(vv + 1e-4) - 0.15) * max(0.0, 1.0 - vv / (R * R));
    }
    float ao = 1.0 - pc.s.y * occ / float(N);
    ao = mix(ao, 1.0, smoothstep(pc.s.z * 0.6, pc.s.z, L));
    o_ao = vec4(clamp(ao, 0.0, 1.0));
}
