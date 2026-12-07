#version 460
// P1 UV-space raster: each triangle is drawn where it lies in the atlas, so every covered texel
// receives the world position and normal of the surface point it stands for.

layout(location = 0) in vec3 inPos;  // NeRF world
layout(location = 1) in vec3 inNrm;
layout(location = 2) in vec2 inUv;   // atlas UV in [0, 1]

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vNrm;

void main() {
  // UV (0,0) -> NDC (-1,-1), the top-left corner in Vulkan: texel row v * size is the same row a
  // sampler reads at UV v, so P4's UVs find these texels again.
  gl_Position = vec4(inUv * 2.0 - 1.0, 0.0, 1.0);
  vPos = inPos;
  vNrm = inNrm;
}
