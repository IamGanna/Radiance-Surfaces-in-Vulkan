#version 460
// P6: linear HDR -> display. The swapchain is B8G8R8A8_UNORM (not an sRGB format), so the sRGB
// transfer function is applied here, in the shader.
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;

layout(set = 0, binding = 0) uniform sampler2D hdr;

layout(push_constant) uniform P6Push {
  float exposure;  // in EV (stops)
  uint mode;       // 0 clamp, 1 Reinhard
  uint encode;     // 1 = radiance (exposure, tonemap, sRGB); 0 = data already in display range
  uint pad;
} pc;

vec3 srgbEncode(vec3 c) {
  return mix(12.92 * c, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}

void main() {
  vec3 c = texture(hdr, vUv).rgb;
  if (pc.encode == 0u) {
    // Debug views (normal, position, uv) are data mapped to colours already: no gamma, or
    // they would look washed out.
    outColor = vec4(clamp(c, 0.0, 1.0), 1.0);
    return;
  }
  c *= exp2(pc.exposure);
  if (pc.mode == 1u) c = c / (1.0 + c);  // Reinhard
  outColor = vec4(srgbEncode(clamp(c, 0.0, 1.0)), 1.0);
}
