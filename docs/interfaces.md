# Interfaces: G-buffer, P5 shading, shared conventions

Status: **draft for review** (Pattharakorn, W1). Kantinun: please check §3 (mesh), §6 (SH) and §7
(network), those are the parts your baker and `network.glsl` must match.

This fixes how the passes talk to each other, so P1–P3 (baker) and P4–P6 (renderer) can be built in
parallel and plug together. Anything marked **[agree]** needs a yes from the named person.

## 1. Coordinate frames

| Frame | Used by | Definition |
|---|---|---|
| **NeRF world** | everything in the renderer and baker | the frame of `transforms_*.json` (Blender: +Z up) |
| mesh file | `mesh.ply` from INGP only | NeRF scale, but NGP axis order |
| NGP | inside `network.glsl` only | `p_ngp = (y, z, x)` of `p_nerf * 0.33 + 0.5`; `d_ngp = (y, z, x)` of `d_nerf` |

- INGP's mesh export undoes scale/offset but not its axis cycle
  (`E:\INGP-RFL\src\marching_cubes.cu` ~l.893), so on load: **`p_nerf = (p.z, p.x, p.y)`**, same for
  normals. A cyclic permutation keeps handedness, so triangle winding is unchanged.
  Verified: `tools/check_mesh_alignment.py` projects the mesh into test views 0/10/100 and gets
  silhouette IoU 0.984/0.981/0.972 vs. the photos' alpha (0.34–0.52 without the swap).
- The NGP conversion is copied from `nerf_loader.h` (`nerf_position_to_ngp`,
  `nerf_direction_to_ngp`, l.92–152) and lives **only** in `network.glsl`. Scale 0.33 and offset 0.5
  come from the snapshot (`snapshot.nerf.dataset.scale/offset`), not hard-coded.
- Camera: NeRF convention, `transform_matrix` = camera-to-world, camera looks down −Z, +Y up.
  Projection from `camera_angle_x` (horizontal FOV), square pixels, principal point at the centre.
  Vulkan clip space has Y down and depth 0..1, so the projection flips Y. Near 0.05, far 20
  (test cameras sit about 4 units from the origin).

## 2. Render resolution

The G-buffer and HDR image use a **render extent independent of the window**:
800×800 for evaluation captures (pixel-aligned with the dataset), 1920×1080 for timing.
P6 scales the HDR image into the window (aspect-preserving). Resizing the window does not touch
P4/P5 resources; changing the render extent recreates them.

## 3. Mesh: file and loader **[agree: Kantinun]**

Proposal: `src/core/mesh.{h,cpp}`, written by Pattharakorn in W2 (P4 needs it first); Kantinun adds
UVs from xatlas in P1.

- Input: `data/<scene>/mesh.ply` (INGP ASCII PLY: x y z nx ny nz r g b; faces `3 i j k`).
  Vertex colours are ignored.
- On first load, write `data/<scene>/mesh.bin`, reused when newer than the PLY:

  ```
  char[8]  magic "RSMESH1\0"
  uint32   vertexCount, indexCount, flags      // flags bit0 = has UV
  float[3] position[vertexCount]               // NeRF world (axes already swapped)
  float[3] normal[vertexCount]                 // NeRF world, normalized
  float[2] uv[vertexCount]                     // only if bit0; atlas UV in [0,1], origin top-left
  uint32   index[indexCount]                   // triangles, PLY winding
  ```
- xatlas splits vertices along seams, so the UV version has more vertices than the PLY. Both
  versions must be the same mesh in the same frame.
- Lego at res 512 is 1.39 M vertices / 2.72 M triangles: fine to rasterize every frame; decimation
  is only for xatlas speed (Kantinun's call).

## 4. P4 G-buffer

| Attachment | Format | Content | Clear |
|---|---|---|---|
| depth | `D32_SFLOAT` | depth, compare `LESS` | 1.0 |
| uv | `R16G16_UNORM` | atlas UV (0,0 until the mesh has UVs) | 0 |
| position | `R32G32B32A32_SFLOAT` | xyz = NeRF world position, **w = 1 covered / 0 background** | 0 |
| normal | `R16G16B16A16_SFLOAT` | xyz = NeRF world normal, normalized; w unused | 0 |

- **UV is UNORM, not RG16F** as in the proposal: a half float has an 11-bit mantissa, a step of
  ~0.0005 near 1.0, which is ~2 texels in a 4K atlas and would break the atlas-size ablation.
  UNORM16 has a constant step of 1/65535.
- Position is stored, not reconstructed from depth: path B feeds it straight into the hash grid,
  and reconstruction error grows with distance. Cost: 16 B/px, 33 MB at 1080p.
- Back-face culling off (thin parts, open marching-cubes surfaces). Interpolated normals, not
  face normals.
- Usage: `COLOR_ATTACHMENT | SAMPLED` (+ `TRANSFER_SRC` for debug captures).

## 5. P5 shading (compute)

One invocation per render pixel, workgroup 8×8. Background pixels (`position.w == 0`) write the
background colour and return, so **path B cost scales with coverage**: report coverage % next to
every P5 timing.

**Descriptor sets** (grouped by how often they change; switching A↔B swaps one set):

| Set | Binding | Type | Content |
|---|---|---|---|
| 0 frame | 0–2 | sampled image, read with `texelFetch` | uv, position, normal |
| 0 frame | 3 | storage image `rgba16f` | HDR output |
| 1 path A | 0 | sampled image array [7] + linear sampler | SH textures (§6) |
| 2 path B | — | defined by `network.glsl` (§7) | network buffers |

- G-buffer is read with `texelFetch` on sampled images: exact (no filtering), stays in
  `SHADER_READ_ONLY_OPTIMAL`, and needs no storage-format support for `R16G16_UNORM`.
- SH textures are sampled with bilinear filtering because a UV falls between texels.

**Push constants** (32 bytes):

```glsl
layout(push_constant) uniform P5Push {
  vec4 camPos;      // xyz = camera position, NeRF world
  uint path;        // 0 = A (SH), 1 = B (network), 2 = debug
  uint shDegree;    // 0, 1, 2
  uint debugView;   // 0 = shaded, 1 = normal, 2 = position, 3 = uv
  uint pad;
};
```

View direction for both paths: **`d = normalize(position.xyz - camPos.xyz)`** (camera → surface),
the same direction INGP gives the network.

**Output:** `rgba16f`, **linear** RGB, alpha = coverage. Background = black (the INGP-RFL baseline
renders and the metrics both use black).

## 6. Spherical harmonics (P2 writes, path A reads) **[agree: Kantinun]**

- Function stored: radiance as a function of **ray direction `d` (camera → surface), NeRF world**.
  P2 samples directions with `dot(d, n) < 0` (the surface is visible from that direction).
- Basis: real SH, orthonormal, degree ≤ 2, implemented once in `shaders/common/sh.glsl`, used by
  both P2 (projection: `c_k = ∫ L(d) Y_k(d) dω`) and P5 (evaluation: `L(d) = Σ c_k Y_k(d)`):

  ```
  Y0 = 0.28209479
  Y1 = -0.48860251 y      Y2 = 0.48860251 z       Y3 = -0.48860251 x
  Y4 = 1.09254843 x y     Y5 = -1.09254843 y z    Y6 = 0.31539157 (2z² - x² - y²)
  Y7 = -1.09254843 x z    Y8 = 0.54627421 (x² - y²)
  ```
- Packing: 9 coefficients × RGB = 27 floats into 7 `R16G16B16A16_SFLOAT` textures (1 spare slot).
  Coefficient `k`, channel `c` (0=R,1=G,2=B) → value index `i = 3k + c` → texture `i / 4`,
  component `i % 4`. Degree 0 needs texture 0 only; degree 1 textures 0–2; degree 2 all 7.
- Atlas size, seam dilation and the file format on disk are Kantinun's; the renderer only needs
  the 7 images and the atlas size.

## 7. Network shader **[agree: Kantinun]**

`shaders/common/network.glsl` is shared by P2 and path B and exposes one function:

```glsl
vec3 evalRadiance(vec3 posNerf, vec3 dirNerf);   // linear RGB
```

- Inputs in NeRF world; conversion to NGP (§1) happens inside.
- Its buffers are declared in `network.glsl` at **set 2**; the host side (`src/network/`) creates
  and binds them. Density is not needed by P5.
- Must match `tools/reference.py` (Thanakrit) before path B is timed.

## 8. P6 tonemap + capture

- Display: sample HDR (linear filter) → × 2^exposure → tonemap (default: clamp) → sRGB encode in
  the shader (the swapchain is `B8G8R8A8_UNORM`, not an sRGB format) → ImGui on top.
- **Evaluation capture** (`--capture-test-views`, W3): render extent 800×800, exposure 0, clamp,
  sRGB encode, 8-bit PNG. No tonemap curve, so the PNGs are comparable with the dataset and the
  INGP-RFL renders. **[verify: Thanakrit]** that INGP trains in linear colour and writes sRGB PNGs,
  using `reference.py`.

## 9. Sync between passes (per frame, one queue)

| Edge | src stage / access | dst stage / access | Layout |
|---|---|---|---|
| previous P5 read → P4 write (WAR) | COMPUTE_SHADER / none | COLOR_ATTACHMENT_OUTPUT / write | UNDEFINED → COLOR_ATTACHMENT_OPTIMAL |
| P4 → P5 (RAW) | COLOR_ATTACHMENT_OUTPUT / write | COMPUTE_SHADER / sampled read | COLOR_ATTACHMENT_OPTIMAL → SHADER_READ_ONLY_OPTIMAL |
| previous P6 read → P5 write (WAR) | FRAGMENT_SHADER / none | COMPUTE_SHADER / storage write | UNDEFINED → GENERAL |
| P5 → P6 (RAW) | COMPUTE_SHADER / storage write | FRAGMENT_SHADER / sampled read | GENERAL → SHADER_READ_ONLY_OPTIMAL |

- Depth: `UNDEFINED → DEPTH_ATTACHMENT_OPTIMAL` before P4 (it is cleared every frame, old contents
  are not needed). `imageBarrier` in `src/core/context.cpp` needs a depth-aspect variant.
- WAR barriers need no access mask on the source side: an execution dependency is enough when the
  earlier access was a read.

## 10. Timestamps

Labels, exactly: `P4 gbuffer`, `P5 shading`, `P6 tonemap+ui` (baker: `P1 uv raster`,
`P2 sh projection`, `P3 dilation`). Report ms with vsync off, at the stated render extent, with
the GPU name.

## Open questions

1. §3 mesh loader owner and `mesh.bin` layout — Kantinun.
2. §6 SH basis/packing/direction and §7 `evalRadiance` signature — Kantinun.
3. §8 linear vs sRGB in INGP's training and PNG output — Thanakrit, via `reference.py`.
