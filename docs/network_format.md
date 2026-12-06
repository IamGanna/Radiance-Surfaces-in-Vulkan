# Weight export and NumPy reference

These tools implement issues #16 and #17, with the image-based fallback from #18.
They run on CPU; CUDA and the Vulkan build are unnecessary for this stage.

## Run on Windows

From the repository root (use `.venv/Scripts/python.exe` to avoid activating scripts):

```powershell
.\.venv\Scripts\python.exe -m pip install -r tools/requirements.txt
.\.venv\Scripts\python.exe tools/export_weights.py data/lego/model.ingp
.\.venv\Scripts\python.exe tools/reference.py data/lego/network.json --generate data/lego/reference_10k.npz --trace
.\.venv\Scripts\python.exe -m unittest discover -s tools -p 'test_*.py' -v
```

For a fresh environment, first run `python -m venv .venv`. Python 3.13 was used
for these CPU tools. An external INGP/pyngp build may need a separate environment.

All model outputs, downloaded sources, fixtures, and validation images belong in
gitignored `data/`. Do not commit INGP-RFL source or trained weights.

## Supported profile and source provenance

The exporter deliberately supports a limited profile: NeRF Synthetic coordinates,
non-HDR RGB, a 3D HashGrid with CoherentPrime hashing and linear interpolation,
FullyFusedMLP networks with ReLU hidden layers, unactivated MLP outputs, and no
`composite_normal`, light-direction inputs, or extra learnable dimensions. Direction
encoding is Composite(SH degree 4, Identity over zero remaining dimensions).
Unsupported profiles and inconsistent parameter counts fail instead of guessing.

Inspected primary sources:

- [INGP-RFL d5054d5](https://github.com/ziyi-zhang/INGP-RFL/tree/d5054d5916f3fd9bb75199e5e28bff40972fc9e5)
  - `include/neural-graphics-primitives/nerf_network.h`: constructor,
    `set_params_impl`, and mixed-precision inference establish parameter order,
    density features before direction features, and padded dimensions.
  - `src/testbed.cu`, `reset_network`: fills in missing per-level scale using
    finest resolution `2048 * aabb_scale` and the number of levels.
  - `include/neural-graphics-primitives/nerf_loader.h`: dataset transforms.
  - `include/neural-graphics-primitives/nerf_device.cuh`: AABB and direction warps.
  - `src/testbed_nerf.cu`, `compute_loss_kernel*` / `extract_srgb_with_activation`,
    and defaults in `testbed.h`: RGB activation and color-space behavior.
- [Its pinned tiny-cuda-nn 833aa0b](https://github.com/NVlabs/tiny-cuda-nn/tree/833aa0bb38a1a53bd54a19b5ab42cf330568e691)
  - `src/fully_fused_mlp.cu`: row-major output-by-input matrices, no biases,
    output width aligned to 16, sequential layer storage.
  - `include/tiny-cuda-nn/encodings/grid.h` and `common_device.h`: level sizes,
    staggered coordinates, hash, interpolation, and SH conventions.
  - `include/tiny-cuda-nn/trainer.h`, `serialize`: inference parameters are saved.

The exact revision used for the supplied training run is unknown. The inspected
revisions are recorded in JSON with `training_commit_confirmed: false`. Exact
parameter accounting and image checks support this interpretation; they do not
prove training-source identity. No upstream source is redistributed here.

## network.bin and network.json: radiance-network-v1

`network.bin` has no header: little-endian IEEE-754 float32, converted exactly
from the snapshot's fp16 inference parameters, in the original parameter order.
The JSON carries the format version, binary filename, SHA-256 digests, dimensions,
activation names, transforms, level scales, and offsets. **Offsets and counts are
in floats, not bytes**; byte offsets are four times the listed float offsets.

For the supplied Lego model:

| Block | Float offset | Count | Matrix shape (output, input) |
|---|---:|---:|---|
| Density hidden | 0 | 2,048 | 64 x 32 |
| Density output/features | 2,048 | 1,024 | 16 x 64 |
| RGB hidden 0 | 3,072 | 2,048 | 64 x 32 |
| RGB hidden 1 | 5,120 | 4,096 | 64 x 64 |
| RGB padded output | 9,216 | 1,024 | 16 x 64 (first 3 are RGB) |
| Hash grid | 10,240 | 11,681,792 | level, vertex, feature |
| Total | 0 | 11,692,032 | 46,768,128 bytes |

Eight levels have four features each, resolutions 16/32/64/128/256/512/1024/2048,
and respectively 4096/32768/262144/524288/524288/524288/524288/524288 vertices.
Per-level scale is 2.0, derived by INGP's rule, not tiny-cuda-nn's generic default.
The first three levels use dense x-fastest indexing. Subsequent levels use
`(x * 1) XOR (y * 2654435761) XOR (z * 805459861)`, with uint32 wraparound,
then modulo the level's vertex count. Features for each vertex are contiguous.

Each level uses `scale = base_resolution * per_level_scale^level - 1`, resolution
`ceil(scale) + 1`, and `p * scale + 0.5` before floor and trilinear interpolation.
Dense vertex counts are rounded up to a multiple of eight and capped at the hash
table capacity. Coordinates are not clamped: boundary indices wrap modulo the table.

The density MLP input is the concatenation of level features, zero-padded to 16
alignment. Its unactivated 16-component output includes the raw density at index 0;
**all 16 components, including density, feed RGB**. Append 16 real SH terms (bands
l=0..3; tiny-cuda-nn calls this degree 4), then pad if necessary. This SH encoding
is separate from the degree-0..2 radiance bake planned for the baker.

## Coordinates, output colors, and precision

Inputs to `Network.evaluate(positions, directions)` are N x 3 float arrays in
NeRF world space. Directions point **from camera toward surface**; the API
normalizes them and rejects zero vectors. Positions undergo dataset scale/offset,
then axis cycle `(x,y,z) -> (y,z,x)`, then normalization by the snapshot AABB.
Directions undergo the same cycle (without translation or scale), the INGP [0,1]
warp, and SH's inverse warp. Mesh PLY positions retain the NGP axis cycle after
scale/offset removal, so the fallback loader converts them with `(z,x,y)` first.

The reference computes FP32 grid interpolation and matrix products. INGP's native
FullyFusedMLP and grid use mixed/half precision; bitwise equality is not expected.
No density-grid occupancy pruning or ray marching happens in this forward pass.

The return dictionary contains:

- `rgb`: sigmoid of the RGB logits in the **training network's color space**.
- `rgb_linear`: RGB converted to linear if the model was trained in sRGB.
- `density_raw`: density MLP output component 0.
- `density`: exponential of raw density, in INGP density units.

Upstream defaults to `training.linear_colors = false`, meaning sRGB network
output for this LDR scene. The training flag is not saved in this snapshot.
Default export therefore uses `--rgb-space srgb`; select `--rgb-space linear`
only if the training run used linear colors. This selection does not change
weights. The renderer should use `rgb_linear` if its shading contract requires
linear RGB, and encode to sRGB once for PNG output. Re-encoding the default raw
`rgb` would incorrectly brighten it. Image checks below support the sRGB choice.

## Per-point fixtures and independent validation

The generated `reference_10k.npz` contains reproducible uniformly distributed
positions in the network AABB, unit directions, and NumPy predictions. Default
seed is 2110479. `--trace` also saves encoding and per-layer arrays for debugging.
These predictions are **not** an independent validation oracle.

To evaluate another input file (same `positions` and `directions` keys):

```powershell
.\.venv\Scripts\python.exe tools/reference.py data/lego/network.json --inputs samples.npz --out predictions.npz --trace
```

For a future INGP/tiny-cuda-nn oracle, save an NPZ with:

- `positions`, `directions`: the sampled NeRF-world inputs, in evaluation order.
- `rgb`: independently computed activated RGB in the declared network color space.
- `oracle_source`: scalar string identifying the native build/revision.
- `network_sha256`: scalar string copied from the exported binary's digest.
- `network_rgb_space`: scalar string matching JSON (`srgb` here).
- Optional intermediate arrays with the same names as `--trace` outputs.

```powershell
.\.venv\Scripts\python.exe tools/validate_reference.py samples data/lego/network.json native_oracle.npz --report data/lego/validation/pointwise.json
```

This reports MAE/max error and any supplied intermediate errors, and exits
nonzero if there are fewer than 10,000 points or RGB MAE exceeds 1e-3. Reusing
NumPy predictions as the oracle is invalid. Stock pyngp bindings in the inspected
source do not expose an arbitrary-point RGB query; a native adapter or a matching
tiny-cuda-nn binding is needed. No native oracle is installed on this machine.

## Image fallback (issue #18)

The fallback rasterizes the extracted mesh on CPU, reconstructs visible surface
points, evaluates the network once per point, and compares with dataset photos
and optionally the supplied native surface render. It uses full 800 x 800 test
views, pixel centers, black background, and sRGB errors. It rejects geometry
crossing the near plane; it is an evaluation helper, not the production renderer.

With original NeRF Synthetic test data in `data/nerf_synthetic/lego`:

```powershell
.\.venv\Scripts\python.exe tools/validate_reference.py image data/lego/network.json --mesh data/lego/mesh.ply --dataset data/nerf_synthetic/lego --view 104 --baseline data/lego/ingp_rfl_test/test_0104_surface_0.50.png --report data/lego/validation/view_104.json
```

Only test views 104 and 105 and the test camera JSON were downloaded locally from
[this dataset mirror](https://huggingface.co/datasets/phuckstnk63/nerf-synthetic/tree/main/nerf_synthetic/lego).
The mirror is incomplete (view 0 RGB is absent), so download other required views
from the original dataset before requesting them. Local `DOWNLOAD_SOURCE.txt`
records attribution; Lego is by Heinzelnisse (CC-BY-NC), via NeRF Synthetic.

Measured locally, FP32 NumPy reference:

| Test view | Surface samples | MAE vs GT | PSNR vs GT | MAE vs INGP surface | INGP surface PSNR vs GT |
|---|---:|---:|---:|---:|---:|
| 104 | 133,731 | 0.006731 | 30.80 dB | 0.003081 | 32.36 dB |
| 105 | 138,716 | 0.006998 | 30.52 dB | 0.003132 | 32.01 dB |

MAE is over all RGB pixels on a 0..1 scale, including background. The comparison
combines mesh approximation, visibility, pixel sampling, anti-aliasing differences,
and network numeric differences; it does not isolate forward-pass error. These
two views are fallback evidence, not 200-view project results or proof of the
1e-3 pointwise criterion. JSON explicitly records that pointwise accuracy remains
unverified. Do not close that stricter validation milestone based on these images.

## GPU implementation (path B and the baker)

`shaders/common/network.glsl` is the one GLSL implementation (used by the baker's P2 and by path B's
P5); `src/network/network.cpp` uploads `network.bin` into one float32 storage buffer plus a 256-byte
uniform buffer (level sizes, matrix offsets, transforms) and refuses a `network.json` with another
architecture. `network.glsl` reproduces `tools/reference.py` step by step, and
`app --test-network` + `tools/check_network.py` compare every stage with it (10,000 samples on the
RTX 3070 Laptop GPU: RGB max abs 1.9e-5, hash-grid encoding max abs 2.2e-4, both float32).

The colour contract is confirmed, not assumed: pyngp reports `training.linear_colors = False`, and on
test poses 0/10/100 the NumPy `rgb_linear` matches pyngp's own surface render (linear) at a mean
absolute error of 0.007-0.009 over the pixels the mesh covers, while the unconverted `rgb` is off by
about 0.2. `network.glsl` therefore returns linear colour (`networkRadiance`) and P6 encodes sRGB once.
