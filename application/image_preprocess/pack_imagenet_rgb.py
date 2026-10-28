#!/usr/bin/env python3
"""
Pack JPEG images into one binary file: RGB row-major, fixed 512×512×3 bytes per image.

Each record is the raw RGB bytes for one resized image, padded with trailing zero bytes
so the total length per image is a multiple of 4096 bytes (4 KiB page alignment).

Default payload size: 512 * 512 * 3 = 786432 bytes (already 4 KiB-aligned).

Layout (repeated for each image in sorted path order):
  [ RGB data ... ][ 0 padding to next 4 KiB boundary ]

CLI: stop before writing the next image if written + padded_size would exceed --max-bytes.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

try:
    from PIL import Image
except ImportError as e:
    print("This script requires Pillow. Install: pip install -r requirements.txt", file=sys.stderr)
    raise SystemExit(1) from e

PAGE = 4096
WIDTH = 512
HEIGHT = 512
CHANNELS = 3
PAYLOAD_LEN = WIDTH * HEIGHT * CHANNELS

JPEG_SUFFIXES = {".jpg", ".jpeg"}


def parse_size_bytes(s: str) -> int:
    """Parse human-readable byte size: plain int, or suffix K/M/G/T (binary, i.e. KiB/MiB)."""
    s = s.strip().upper()
    m = re.fullmatch(r"(\d+)\s*([KMGT])?", s)
    if not m:
        raise ValueError(f"invalid size: {s!r}")
    n = int(m.group(1))
    suf = m.group(2)
    if not suf:
        return n
    mult = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}[suf]
    return n * mult


def align_up(length: int, align: int) -> int:
    return (length + align - 1) // align * align


def iter_jpeg_paths(root: Path, recursive: bool) -> list[Path]:
    if recursive:
        paths: list[Path] = []
        for dirpath, _dirnames, filenames in os.walk(root):
            for name in filenames:
                p = Path(dirpath) / name
                if p.suffix.lower() in JPEG_SUFFIXES:
                    paths.append(p)
    else:
        paths = [
            root / name
            for name in os.listdir(root)
            if (root / name).is_file() and (root / name).suffix.lower() in JPEG_SUFFIXES
        ]
    return sorted(paths)


def image_to_rgb_bytes(path: Path) -> bytes:
    with Image.open(path) as im:
        im = im.convert("RGB")
        im = im.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
        return im.tobytes()


def main() -> int:
    p = argparse.ArgumentParser(description="Pack JPEGs to one RGB binary with 4 KiB alignment.")
    p.add_argument("--input", "-i", type=Path, required=True, help="Directory containing JPEG files")
    p.add_argument("--output", "-o", type=Path, required=True, help="Output binary path")
    p.add_argument(
        "--max-bytes",
        type=str,
        required=True,
        help="Maximum output size (e.g. 2G, 2048M, or raw integer bytes)",
    )
    p.add_argument("--recursive", "-r", action="store_true", help="Recurse into subdirectories")
    p.add_argument("--dry-run", action="store_true", help="Only count and report; do not write output")
    args = p.parse_args()

    try:
        max_bytes = parse_size_bytes(args.max_bytes)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    root = args.input.resolve()
    if not root.is_dir():
        print(f"error: not a directory: {root}", file=sys.stderr)
        return 2

    paths = iter_jpeg_paths(root, args.recursive)
    padded_len = align_up(PAYLOAD_LEN, PAGE)
    if padded_len > max_bytes:
        print(
            f"error: single image padded size ({padded_len} bytes) exceeds --max-bytes ({max_bytes})",
            file=sys.stderr,
        )
        return 2

    written = 0
    count = 0
    stopped_by_limit = False

    out_f = None
    if not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out_f = open(args.output, "wb")

    try:
        for img_path in paths:
            if written + padded_len > max_bytes:
                stopped_by_limit = True
                break
            try:
                payload = image_to_rgb_bytes(img_path)
            except OSError as e:
                print(f"warning: skip {img_path}: {e}", file=sys.stderr)
                continue
            if len(payload) != PAYLOAD_LEN:
                print(
                    f"warning: skip {img_path}: unexpected payload length {len(payload)} (expected {PAYLOAD_LEN})",
                    file=sys.stderr,
                )
                continue
            pad = padded_len - len(payload)
            if out_f is not None:
                out_f.write(payload)
                if pad:
                    out_f.write(b"\x00" * pad)
            written += padded_len
            count += 1
    finally:
        if out_f is not None:
            out_f.close()

    print(f"images written: {count}")
    print(f"bytes written: {written}")
    if stopped_by_limit:
        print("stopped: reached --max-bytes before processing remaining files")
    if not args.dry_run:
        print(f"output: {args.output.resolve()}")
    else:
        print("dry-run: no file written")

    return 0


if __name__ == "__main__":
    sys.exit(main())
