#version 460

layout(location = 0) in vec3 vPos;
layout(location = 1) in vec3 vNrm;

layout(location = 0) out vec4 outPos;  // RGBA32F: xyz world position, w = 1 (covered); cleared to 0
layout(location = 1) out vec4 outNrm;  // RGBA16F: xyz world normal, renormalised

void main() {
  outPos = vec4(vPos, 1.0);
  outNrm = vec4(normalize(vNrm), 0.0);
}
