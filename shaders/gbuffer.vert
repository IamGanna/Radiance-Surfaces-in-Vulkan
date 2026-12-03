#version 460

layout(location = 0) in vec3 inPos;  // NeRF world
layout(location = 1) in vec3 inNrm;  // NeRF world, unit length

layout(push_constant) uniform Push { mat4 viewProj; } pc;

layout(location = 0) out vec3 vPos;
layout(location = 1) out vec3 vNrm;

void main() {
  gl_Position = pc.viewProj * vec4(inPos, 1.0);
  vPos = inPos;
  vNrm = inNrm;
}
