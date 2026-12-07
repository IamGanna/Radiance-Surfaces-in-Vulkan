#version 460

layout(location = 0) in vec3 inPos;  // NeRF world
layout(location = 1) in vec3 inNrm;  // NeRF world, unit length
layout(location = 2) in vec2 inUv;   // atlas UV in [0, 1] (all 0 for a mesh without atlas)

layout(push_constant) uniform Push { mat4 viewProj; } pc;

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vNrm;
layout(location = 2) out vec2 vUv;

void main() {
  gl_Position = pc.viewProj * vec4(inPos, 1.0);
  vPos = inPos;
  vNrm = inNrm;
  vUv = inUv;
}
