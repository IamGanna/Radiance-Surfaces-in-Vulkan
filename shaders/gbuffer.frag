#version 460

layout(location = 0) in vec3 vPos;
layout(location = 1) in vec3 vNrm;
layout(location = 2) in vec2 vUv;

layout(location = 0) out vec2 outUv;    // R16G16_UNORM: atlas UV, path A samples the SH textures here
layout(location = 1) out vec4 outPos;   // RGBA32F: xyz world position, w = 1 (covered)
layout(location = 2) out vec4 outNrm;   // RGBA16F: xyz world normal (interpolated, renormalised)

void main() {
  outUv = vUv;
  outPos = vec4(vPos, 1.0);
  outNrm = vec4(normalize(vNrm), 0.0);
}
