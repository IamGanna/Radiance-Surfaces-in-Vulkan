// The trained INGP-RFL network (hash grid + density MLP + direction SH + colour MLP) as GLSL.
// One implementation, used by the baker's P2 and by path B's P5 (CLAUDE.md). The layout it reads
// is documented in docs/network_format.md and checked against tools/reference.py (NumPy) by
// `app --test-network` + tools/check_network.py.
//
// The including shader must enable GL_EXT_control_flow_attributes (for [[unroll]]) and must choose
// the descriptor set with `#define NET_SET <n>` before the include (shade_b.comp and
// network_test.comp both use set 1; without the define the shader does not compile).
// Binding 0 = weights (float32 SSBO = network.bin, read as vec4), binding 1 = NetworkMeta (UBO).
//
// The architecture is fixed here (8 levels x 4 features, 32 -> 64 -> 16 density MLP, 32 -> 64 -> 64
// -> 16 colour MLP, no biases); src/network/network.cpp refuses any network.json that differs.
//
// Speed: all vectors are vec4 arrays and every matrix row is read with vec4 loads (a row of the
// 32-, 64-wide matrices is 8, 16 vec4). Hidden activations that are only consumed once are never
// stored: each neuron of a hidden layer is pushed straight into the next layer's accumulators, so
// a thread keeps tens of registers instead of arrays of 64 floats that the compiler may place in
// slow local memory. Loops that index those arrays are unrolled for the same reason.

const uint NET_LEVELS = 8u;   // hash grid levels, each gives one vec4 of features

// std140, mirrors NetworkMeta in src/network/network.h (256 bytes).
struct NetLevel {
  uint resolution;
  uint vertices;
  uint offset;  // in floats, from the start of the weights buffer (a multiple of 4)
  uint dense;   // 1: dense x-fastest index, 0: CoherentPrime hash (resolution^3 may overflow uint)
};
// Every offset below is a multiple of 4 floats and every matrix row has 32 or 64 columns, so the
// whole file is addressed in vec4 units: float offset >> 2.
layout(set = NET_SET, binding = 0, std430) readonly buffer NetWeights { vec4 netW[]; };
layout(set = NET_SET, binding = 1, std140) uniform NetMeta {
  vec4 offsetScale;     // xyz = dataset offset, w = dataset scale (NeRF world -> NGP)
  vec4 aabbMin;
  vec4 aabbMax;
  vec4 levelScale[2];   // per level: base * perLevelScale^l - 1, packed 4 per vec4
  NetLevel level[8];
  uvec4 densityOff;     // x = hidden layer (64x32), y = output layer (16x64), offsets in floats
  uvec4 colorOff;       // x = layer 0 (64x32), y = layer 1 (64x64), z = output layer (16x64)
  uvec4 flags;          // x = 1: the network outputs sRGB-space colour (convert to linear)
} netMeta;

// The MLP weights (the first 10240 floats of the file = 2560 vec4) are copied into shared
// memory once per workgroup: every thread reads the same weight at the same time, which shared
// memory serves in one transaction instead of a global load per vec4. Every invocation of the
// workgroup must call netInitShared() before anything else (it ends in a barrier, so it must not
// come after an early `return`).
// They are stored as packed fp16 (20 KB instead of 40 KB, so they fit GPUs with 32 KB of shared
// memory such as the AMD 860M). This is exact: the snapshot's weights are fp16, network.bin only
// widened them to float32.
const uint NET_MLP_VEC4 = 2560u;
shared uvec2 netShared[NET_MLP_VEC4];
void netInitShared() {
  const uint n = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z;
  for (uint i = gl_LocalInvocationIndex; i < NET_MLP_VEC4; i += n)
    netShared[i] = uvec2(packHalf2x16(netW[i].xy), packHalf2x16(netW[i].zw));
  barrier();  // execution + shared-memory barrier: all copies done before any thread reads
}
// Four MLP weights (one vec4 of the file) from shared memory.
vec4 netWeight(uint i) {
  return vec4(unpackHalf2x16(netShared[i].x), unpackHalf2x16(netShared[i].y));
}

// Hash grid, 8 levels: enc[l] = the 4 interpolated features of level l. `pn` is the position
// normalised to the network's AABB ([0,1]^3 inside).
// Same arithmetic as tools/reference.py encode_positions: scaled = pn * scale + 0.5 (one fma),
// floor, trilinear weights, unsigned 32-bit wraparound for the hash and the index.
void netEncodePosition(vec3 pn, out vec4 enc[8]) {
  [[unroll]] for (uint l = 0u; l < NET_LEVELS; ++l) {
    const float scale = netMeta.levelScale[l >> 2][l & 3u];
    const vec3 pf = fma(pn, vec3(scale), vec3(0.5));
    const vec3 fl = floor(pf);
    const vec3 fr = pf - fl;
    const uvec3 base = uvec3(ivec3(fl));  // negative cells wrap, like numpy's astype(uint32)
    const uint res = netMeta.level[l].resolution;
    const uint verts = netMeta.level[l].vertices;
    const uint off4 = netMeta.level[l].offset >> 2;
    const bool dense = netMeta.level[l].dense != 0u;
    vec4 acc = vec4(0.0);
    [[unroll]] for (uint c = 0u; c < 8u; ++c) {
      const uvec3 bits = uvec3(c & 1u, (c >> 1) & 1u, (c >> 2) & 1u);
      const uvec3 g = base + bits;
      const vec3 wv = mix(1.0 - fr, fr, vec3(bits));
      uint idx = dense ? (g.x + g.y * res + g.z * res * res)
                       : (g.x ^ (g.y * 2654435761u) ^ (g.z * 805459861u));
      idx %= verts;
      acc += (wv.x * wv.y * wv.z) * netW[off4 + idx];  // the 4 features of a vertex = one vec4
    }
    enc[l] = acc;
  }
}

// Dot product of row `row4` (given in vec4 units) of a matrix with a vector of 8 / 16 vec4.
float netDot8(uint row4, const vec4 v[8]) {
  float s = 0.0;
  [[unroll]] for (uint k = 0u; k < 8u; ++k) s += dot(netWeight(row4 + k), v[k]);
  return s;
}
float netDot16(uint row4, const vec4 v[16]) {
  float s = 0.0;
  [[unroll]] for (uint k = 0u; k < 16u; ++k) s += dot(netWeight(row4 + k), v[k]);
  return s;
}

// Density MLP: 32 -> 64 (ReLU) -> 16. Matrices are row-major (output, input), no biases.
// All 16 outputs feed the colour MLP; feat[0].x is the raw density (log space).
// The 64 hidden neurons are produced four at a time and immediately multiplied into the 16 outputs.
void netDensityMlp(const vec4 enc[8], out vec4 feat[4]) {
  const uint w0 = netMeta.densityOff.x >> 2;  // 64 rows of 8 vec4
  const uint w1 = netMeta.densityOff.y >> 2;  // 16 rows of 16 vec4
  float f[16];
  [[unroll]] for (uint r = 0u; r < 16u; ++r) f[r] = 0.0;
  for (uint q = 0u; q < 16u; ++q) {
    vec4 h;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) h[j] = max(netDot8(w0 + (q * 4u + j) * 8u, enc), 0.0);
    [[unroll]] for (uint r = 0u; r < 16u; ++r) f[r] += dot(netWeight(w1 + r * 16u + q), h);
  }
  [[unroll]] for (uint r = 0u; r < 4u; ++r) feat[r] = vec4(f[4u * r], f[4u * r + 1u], f[4u * r + 2u], f[4u * r + 3u]);
}

// Real spherical harmonics up to l = 3 (tiny-cuda-nn "degree 4"), `d` a unit vector in the
// network's axes. Not the SH of the baker (degree 0..2 radiance), this one encodes the direction.
void netDirectionSh(vec3 d, out vec4 sh[4]) {
  const float x = d.x, y = d.y, z = d.z;
  const float x2 = x * x, y2 = y * y, z2 = z * z;
  sh[0] = vec4(0.28209479177387814, -0.48860251190291987 * y, 0.48860251190291987 * z,
               -0.48860251190291987 * x);
  sh[1] = vec4(1.0925484305920792 * x * y, -1.0925484305920792 * y * z,
               0.94617469575755997 * z2 - 0.31539156525251999, -1.0925484305920792 * x * z);
  sh[2] = vec4(0.54627421529603959 * (x2 - y2), 0.59004358992664352 * y * (-3.0 * x2 + y2),
               2.8906114426405538 * x * y * z, 0.45704579946446572 * y * (1.0 - 5.0 * z2));
  sh[3] = vec4(0.3731763325901154 * z * (5.0 * z2 - 3.0), 0.45704579946446572 * x * (1.0 - 5.0 * z2),
               1.4453057213202769 * z * (x2 - y2), 0.59004358992664352 * x * (-x2 + 3.0 * y2));
}

// Colour MLP: [density feat (16), direction SH (16)] -> 64 -> 64 (ReLU) -> 3 logits (of 16 padded
// outputs, only the first 3 are RGB so only those rows are computed). The 64 neurons of the last
// hidden layer are consumed four at a time by the 3 output rows, so they are never stored.
vec3 netColorMlp(const vec4 feat[4], const vec4 sh[4]) {
  vec4 x[8];
  [[unroll]] for (uint i = 0u; i < 4u; ++i) {
    x[i] = feat[i];
    x[4u + i] = sh[i];
  }
  const uint c0 = netMeta.colorOff.x >> 2;  // 64 rows of 8 vec4
  const uint c1 = netMeta.colorOff.y >> 2;  // 64 rows of 16 vec4
  const uint c2 = netMeta.colorOff.z >> 2;  // 16 rows of 16 vec4 (first 3 used)
  vec4 h0[16];
  [[unroll]] for (uint q = 0u; q < 16u; ++q) {
    [[unroll]] for (uint j = 0u; j < 4u; ++j) h0[q][j] = max(netDot8(c0 + (q * 4u + j) * 8u, x), 0.0);
  }
  vec3 logits = vec3(0.0);
  for (uint q = 0u; q < 16u; ++q) {
    vec4 h;
    [[unroll]] for (uint j = 0u; j < 4u; ++j) h[j] = max(netDot16(c1 + (q * 4u + j) * 16u, h0), 0.0);
    [[unroll]] for (uint r = 0u; r < 3u; ++r) logits[r] += dot(netWeight(c2 + r * 16u + q), h);
  }
  return logits;
}

// NeRF world -> network space: dataset scale/offset, axis cycle (x,y,z) -> (y,z,x), AABB
// normalisation (the order tools/reference.py _forward uses). The viewing direction (camera ->
// surface, unit length) only gets the axis cycle; INGP's [0,1] warp and the SH's inverse warp
// cancel up to rounding, so they are left out.
vec3 netPositionToUnit(vec3 posWorld) {
  const vec3 p = (posWorld * netMeta.offsetScale.w + netMeta.offsetScale.xyz).yzx;
  return (p - netMeta.aabbMin.xyz) / (netMeta.aabbMax.xyz - netMeta.aabbMin.xyz);
}
vec3 netDirectionToNet(vec3 dirWorld) { return normalize(dirWorld).yzx; }

vec3 netSigmoid(vec3 l) { return 1.0 / (1.0 + exp(-l)); }
vec3 netSrgbToLinear(vec3 c) {
  c = max(c, 0.0);
  return mix(pow((c + 0.055) / 1.055, vec3(2.4)), c / 12.92, lessThanEqual(c, vec3(0.04045)));
}

// The position half of the network (hash grid + density MLP). The baker's P2 runs it once per
// texel and networkColor once per direction.
void networkFeatures(vec3 posWorld, out vec4 feat[4]) {
  vec4 enc[8];
  netEncodePosition(netPositionToUnit(posWorld), enc);
  netDensityMlp(enc, feat);
}

// Radiance towards a camera that looks along `dirWorld` (camera -> surface), from the features of
// the surface point. Linear RGB, ready for P6, which encodes sRGB once.
vec3 networkColor(const vec4 feat[4], vec3 dirWorld) {
  vec4 sh[4];
  netDirectionSh(netDirectionToNet(dirWorld), sh);
  const vec3 rgb = netSigmoid(netColorMlp(feat, sh));
  // INGP-RFL trains with linear_colors = false: the network output is sRGB-space and the renderer
  // converts it to linear per sample (checked against pyngp, docs/network_format.md).
  return netMeta.flags.x != 0u ? netSrgbToLinear(rgb) : rgb;
}

// Radiance leaving the surface point `posWorld` towards the camera that looks along `dirWorld`.
vec3 networkRadiance(vec3 posWorld, vec3 dirWorld) {
  vec4 feat[4];
  networkFeatures(posWorld, feat);
  return networkColor(feat, dirWorld);
}
