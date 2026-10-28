#!/usr/bin/env python3
"""
Pack SSSP graph .col/.dst/.val into one 4KB-aligned binary blob.

Output:
  - sssp_graph.packed.bin (default): concatenated sections, each padded to 4KB
  - sssp_graph_meta.json (default): offsets/sizes/padding/hash for parsing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass

PAGE_SIZE = 4096
CHUNK_SIZE = 8 * 1024 * 1024


@dataclass
class SectionMeta:
    path: str
    offset: int
    raw_size: int
    padded_size: int
    pad_bytes: int
    sha256: str


def aligned_size(raw_size: int, page_size: int) -> tuple[int, int]:
    rem = raw_size % page_size
    pad_bytes = (page_size - rem) % page_size
    return raw_size + pad_bytes, pad_bytes


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(CHUNK_SIZE)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def copy_with_padding(src_path: str, dst_fh, page_size: int) -> tuple[int, int]:
    raw_size = os.path.getsize(src_path)
    _, pad_bytes = aligned_size(raw_size, page_size)

    with open(src_path, "rb") as src_fh:
        while True:
            chunk = src_fh.read(CHUNK_SIZE)
            if not chunk:
                break
            dst_fh.write(chunk)

    if pad_bytes:
        dst_fh.write(b"\x00" * pad_bytes)

    return raw_size, pad_bytes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--col", required=True, help="Input .col file path")
    p.add_argument("--dst", required=True, help="Input .dst file path")
    p.add_argument("--val", required=True, help="Input .val file path")
    p.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="Directory for packed bin and metadata json (default: cwd)",
    )
    p.add_argument(
        "--bin-name",
        default="sssp_graph.packed.bin",
        help="Output packed bin filename (default: sssp_graph.packed.bin)",
    )
    p.add_argument(
        "--meta-name",
        default="sssp_graph_meta.json",
        help="Output metadata filename (default: sssp_graph_meta.json)",
    )
    p.add_argument(
        "--page-size",
        type=int,
        default=PAGE_SIZE,
        help="Alignment size in bytes (default: 4096)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned layout without writing files",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    col_path = os.path.abspath(args.col)
    dst_path = os.path.abspath(args.dst)
    val_path = os.path.abspath(args.val)
    for path in (col_path, dst_path, val_path):
        if not os.path.isfile(path):
            print(f"Not a file: {path}", file=sys.stderr)
            return 1
    if args.page_size <= 0:
        print("--page-size must be > 0", file=sys.stderr)
        return 1

    col_raw = os.path.getsize(col_path)
    dst_raw = os.path.getsize(dst_path)
    val_raw = os.path.getsize(val_path)
    col_padded, col_pad = aligned_size(col_raw, args.page_size)
    dst_padded, dst_pad = aligned_size(dst_raw, args.page_size)
    val_padded, val_pad = aligned_size(val_raw, args.page_size)

    col_meta = SectionMeta(
        path=col_path,
        offset=0,
        raw_size=col_raw,
        padded_size=col_padded,
        pad_bytes=col_pad,
        sha256=sha256_file(col_path),
    )
    dst_meta = SectionMeta(
        path=dst_path,
        offset=col_padded,
        raw_size=dst_raw,
        padded_size=dst_padded,
        pad_bytes=dst_pad,
        sha256=sha256_file(dst_path),
    )
    val_meta = SectionMeta(
        path=val_path,
        offset=col_padded + dst_padded,
        raw_size=val_raw,
        padded_size=val_padded,
        pad_bytes=val_pad,
        sha256=sha256_file(val_path),
    )
    total_packed_size = col_padded + dst_padded + val_padded

    out_dir = os.path.abspath(args.output_dir)
    bin_path = os.path.join(out_dir, args.bin_name)
    meta_path = os.path.join(out_dir, args.meta_name)

    meta = {
        "page_size": args.page_size,
        "packed_bin_path": os.path.abspath(bin_path),
        "packed_size": total_packed_size,
        "sections": {
            "col": col_meta.__dict__,
            "dst": dst_meta.__dict__,
            "val": val_meta.__dict__,
        },
    }

    if args.dry_run:
        print(json.dumps(meta, indent=2))
        return 0

    os.makedirs(out_dir, exist_ok=True)

    with open(bin_path, "wb") as out_fh:
        copy_with_padding(col_path, out_fh, args.page_size)
        copy_with_padding(dst_path, out_fh, args.page_size)
        copy_with_padding(val_path, out_fh, args.page_size)

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"Wrote {bin_path} ({total_packed_size} bytes)")
    print(f"Wrote {meta_path}")
    print()
    print("Example: write packed graph to NVMf target:")
    print(
        "  bin_striped_write --transport=rdma --traddr=HOST --trsvcid=PORT --nqn=NQN "
        f"--input={bin_path} --page-size={args.page_size} --iodepth=32"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
