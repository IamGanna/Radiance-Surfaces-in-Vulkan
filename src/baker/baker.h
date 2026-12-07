#pragma once
#include "core/context.h"

#include <string>

// The baker (`app --bake`), run once per scene and setting:
//   P1 UV-space raster   atlas mesh drawn at its UVs -> posTex RGBA32F, nrmTex RGBA16F
//   P2 field eval + fit  per covered texel: network in `dirs` hemisphere directions, least-squares
//                        SH fit of degree `degree` -> 7 RGBA16F SH textures (layout: shaders/common/sh.glsl)
//   P3 seam dilation     texels around the charts copy the nearest baked texel
// Output, bakePath() below, little-endian:
//   uint32 magic "RSH1", size (texels per side), degree, dirs
//   7 SH textures, each size * size RGBA16F, row by row (texel (x, y) at UV ((x+.5)/size, (y+.5)/size))
//   posTex (RGBA32F) and nrmTex (RGBA16F), same layout: tools/check_bake.py compare needs them
struct BakeOptions {
  uint32_t atlas = 4096;  // texels per side; 2048 is too coarse for the ~220k charts of the 512 mesh (24.4 dB vs 28.1)
  uint32_t dirs = 64;     // network evaluations per texel
  uint32_t degree = 2;    // SH degree 0, 1, 2
};

// data/lego/sh_<atlas>_d<degree>.bin, or ..._n<dirs>.bin for a direction count other than 64.
std::string bakePath(uint32_t atlas, uint32_t degree, uint32_t dirs);

// Returns 0 on success. Loads or builds the atlas mesh (src/baker/uv_atlas.h) first.
int runBake(Context& ctx, const std::string& networkJson, const BakeOptions& opt);
