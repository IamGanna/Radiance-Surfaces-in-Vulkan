"""Print the structure of an Instant NGP / INGP-RFL snapshot (.ingp / .msgpack).

The file is msgpack, optionally compressed. The compression is detected from the magic
bytes (gzip, zlib, zstd, or none) instead of assumed from the extension.

Usage: python tools/inspect_snapshot.py data/lego/model.ingp [--max-list 8]
"""
import argparse
import gzip
import json
import sys
import zlib

import msgpack


def decompress(data: bytes) -> tuple[bytes, str]:
    if data[:2] == b"\x1f\x8b":
        return gzip.decompress(data), "gzip"
    if data[:4] == b"\x28\xb5\x2f\xfd":
        import zstandard
        return zstandard.ZstdDecompressor().decompressobj().decompress(data), "zstd"
    if len(data) >= 2 and data[:1] == b"\x78" and data[1] in (0x01, 0x5E, 0x9C, 0xDA):
        return zlib.decompress(data), "zlib"
    return data, "none"


def is_plain(v) -> bool:
    """True for values small enough to print inline as JSON."""
    if isinstance(v, (bool, int, float, str)) or v is None:
        return True
    if isinstance(v, list):
        return len(v) <= 16 and all(isinstance(x, (bool, int, float, str)) for x in v)
    return False


def describe(v, max_list: int) -> str:
    if isinstance(v, (bytes, bytearray)):
        n = len(v)
        return f"<binary {n} bytes = {n // 2} x f16 / {n // 4} x f32>"
    if isinstance(v, list):
        if is_plain(v):
            return json.dumps(v)
        head = ", ".join(json.dumps(x) if is_plain(x) else type(x).__name__ for x in v[:max_list])
        return f"<list len={len(v)}> [{head}{', ...' if len(v) > max_list else ''}]"
    if isinstance(v, str) and len(v) > 120:
        return json.dumps(v[:120]) + "..."
    return json.dumps(v)


def walk(node, indent: int, max_list: int, out) -> None:
    pad = "  " * indent
    if isinstance(node, dict):
        for k, v in node.items():
            if isinstance(v, dict):
                out.write(f"{pad}{k}: {{{len(v)} keys}}\n")
                walk(v, indent + 1, max_list, out)
            elif isinstance(v, list) and v and isinstance(v[0], dict):
                out.write(f"{pad}{k}: <list len={len(v)} of dict> (showing [0])\n")
                walk(v[0], indent + 1, max_list, out)
            else:
                out.write(f"{pad}{k}: {describe(v, max_list)}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("snapshot")
    ap.add_argument("--max-list", type=int, default=8, help="list items shown before eliding")
    args = ap.parse_args()

    with open(args.snapshot, "rb") as f:
        data = f.read()
    raw, codec = decompress(data)
    print(f"file: {args.snapshot}  ({len(data)} bytes on disk, compression: {codec}, {len(raw)} bytes msgpack)")

    snap = msgpack.unpackb(raw, raw=False, strict_map_key=False)
    print(f"top-level type: {type(snap).__name__}\n")
    walk(snap, 0, args.max_list, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
