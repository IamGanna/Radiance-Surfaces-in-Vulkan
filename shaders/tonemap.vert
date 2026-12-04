#version 460
// Fullscreen triangle: no vertex buffer. uv (0,0) is the top-left of the viewport, which is
// row 0 of the sampled image.
layout(location = 0) out vec2 vUv;

void main() {
  vec2 uv = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
  vUv = uv;
  gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}
