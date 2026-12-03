"""Independent NumPy check of `app --mesh-info`: parses the INGP PLY without the C++ loader and
prints the same lines, so the two outputs can be diffed.

    python tools/check_mesh_load.py data/lego/mesh.ply > a.txt
    build/Debug/app.exe --mesh-info data/lego/mesh.ply | grep -v parse_ms > b.txt

INGP's mesh keeps NGP axis order; NeRF world is (z, x, y) of the file's (x, y, z).
"""
import sys

import numpy as np


def main(path):
    raw = open(path, "rb").read()
    end = raw.index(b"end_header") + len(b"end_header")
    header = raw[:end].decode()
    body = raw[end:].lstrip(b"\r\n")
    nv = nf = None
    for line in header.splitlines():
        if line.startswith("element vertex"):
            nv = int(line.split()[2])
        if line.startswith("element face"):
            nf = int(line.split()[2])
    lines = body.split(b"\n")
    v = np.fromstring(b"\n".join(lines[:nv]), sep=" ", dtype=np.float64).reshape(nv, 9)
    f = np.fromstring(b"\n".join(lines[nv:nv + nf]), sep=" ", dtype=np.int64).reshape(nf, 4)
    assert (f[:, 0] == 3).all(), "non-triangle face"
    assert f[:, 1:].min() >= 0 and f[:, 1:].max() < nv, "index out of range"

    p = v[:, [2, 0, 1]]  # (z, x, y)
    n = v[:, [5, 3, 4]]
    ln = np.linalg.norm(n, axis=1)
    print(f"vertices {nv}")
    print(f"triangles {nf}")
    print("bbox_min %.5f %.5f %.5f" % tuple(p.min(axis=0)))
    print("bbox_max %.5f %.5f %.5f" % tuple(p.max(axis=0)))
    print("normal_len %.4f %.4f zero %d" % (ln.min(), ln.max(), int((ln <= 1e-6).sum())))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/lego/mesh.ply")
