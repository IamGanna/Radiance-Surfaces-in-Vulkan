#pragma once
#include "core/mesh.h"

#include <string>

// Atlas mesh: data/lego/mesh.ply (the marching-cubes export at resolution 512, 2.7 M triangles)
// unwrapped by xatlas, cached in data/lego/atlas.bin. The 256 export unwraps faster but its surface
// is too far off: path B on it scores 23.2 dB instead of 28.8 (path A 23.1, so the bake was not
// the problem).
// One atlas serves every bake resolution: the UVs are in [0, 1]. xatlas is asked for 2048 with 4
// texels of padding, but with so many small charts it grows the atlas (to about 8088 for the 512
// mesh), so the gap between charts is ~2 texels in a 4096 bake and ~1 texel in a 2048 bake.
constexpr const char* ATLAS_SOURCE_PATH = "data/lego/mesh.ply";
constexpr const char* ATLAS_MESH_PATH = "data/lego/atlas.bin";
constexpr uint32_t ATLAS_LAYOUT_RESOLUTION = 2048;
// Texels between charts xatlas is asked for at ATLAS_LAYOUT_RESOLUTION. P3 searches this far (scaled
// to the bake size), at least as far as the real gap, so every gap texel gets its nearest chart.
constexpr uint32_t ATLAS_PADDING = 4;

// Unwraps `in` with xatlas into one atlas. `out` gets xatlas's vertices (a vertex on a chart seam
// is split, so there are more than in `in`), their UVs and the new indices. Slow: minutes.
bool buildAtlas(const MeshCpu& in, MeshCpu& out, std::string& err);

// Loads ATLAS_MESH_PATH, or builds it from ATLAS_SOURCE_PATH and saves it first if it is missing.
bool loadOrBuildAtlas(MeshCpu& out, std::string& err);
