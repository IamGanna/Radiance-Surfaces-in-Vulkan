// Real spherical harmonics, degree 0-2 (9 functions), for the baked radiance of path A. Same order
// and constants as sh_basis in tools/check_bake.py. Used by the baker's P2 (fit) and path A's P5
// (evaluation). The SH are in world axes, so evaluating them needs no tangent frame.
//
// Storage: coefficient k of colour channel c is float 3k + c of a texel; 27 floats + 1 coverage
// fill the 7 RGBA16F SH textures (texture t holds floats 4t .. 4t + 3). Coverage (float 27):
// 1 = baked by P2, 0.5 = filled by P3's seam dilation, 0 = empty.
const uint SH_TEXTURES = 7u;

void shBasis(vec3 d, out float y[9]) {
  y[0] = 0.28209479177387814;
  y[1] = -0.4886025119029199 * d.y;
  y[2] = 0.4886025119029199 * d.z;
  y[3] = -0.4886025119029199 * d.x;
  y[4] = 1.0925484305920792 * d.x * d.y;
  y[5] = -1.0925484305920792 * d.y * d.z;
  y[6] = 0.31539156525252005 * (3.0 * d.z * d.z - 1.0);
  y[7] = -1.0925484305920792 * d.x * d.z;
  y[8] = 0.5462742152960396 * (d.x * d.x - d.y * d.y);
}
