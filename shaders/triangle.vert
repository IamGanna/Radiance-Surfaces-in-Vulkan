#version 460
layout(location = 0) out vec3 vColor;

const vec2 POS[3] = vec2[](vec2(0.0, -0.5), vec2(0.5, 0.5), vec2(-0.5, 0.5));
const vec3 COL[3] = vec3[](vec3(1, 0, 0), vec3(0, 1, 0), vec3(0, 0, 1));

void main() {
  gl_Position = vec4(POS[gl_VertexIndex], 0.0, 1.0);
  vColor = COL[gl_VertexIndex];
}
