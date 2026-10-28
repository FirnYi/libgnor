#!/usr/bin/env python3
"""
Pad a GPT-2 checkpoint .bin to a multiple of 4096 bytes and emit model_meta.json
for use with train_gpt2_nvmf + bin_striped_write (same striping as libnvmf tools).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

PAGE_SIZE = 4096


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input_bin", help="Original model .bin (e.g. gpt2_124M_bf16.bin)")
    p.add_argument(
        "-o",
        "--output-dir",
        default=".",
        help="Directory for model_meta.json and padded output (default: cwd)",
    )
    p.add_argument(
        "--padded-name",
        default="model.padded.bin",
        help="Filename for padded blob inside output-dir (default: model.padded.bin)",
    )
    p.add_argument(
        "--meta-name",
        default="model_meta.json",
        help="Metadata JSON filename (default: model_meta.json)",
    )
    args = p.parse_args()

    in_path = os.path.abspath(args.input_bin)
    if not os.path.isfile(in_path):
        print(f"Not a file: {in_path}", file=sys.stderr)
        return 1

    raw_size = os.path.getsize(in_path)
    rem = raw_size % PAGE_SIZE
    pad_bytes = (PAGE_SIZE - rem) % PAGE_SIZE
    padded_size = raw_size + pad_bytes

    out_dir = os.path.abspath(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    padded_path = os.path.join(out_dir, args.padded_name)
    meta_path = os.path.join(out_dir, args.meta_name)

    with open(in_path, "rb") as f:
        data = f.read()
    assert len(data) == raw_size

    h = hashlib.sha256(data).hexdigest()

    with open(padded_path, "wb") as f:
        f.write(data)
        if pad_bytes:
            f.write(b"\x00" * pad_bytes)

    meta = {
        "source_path": in_path,
        "raw_size": raw_size,
        "padded_size": padded_size,
        "pad_bytes": pad_bytes,
        "page_size": PAGE_SIZE,
        "source_sha256": h,
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"Wrote {padded_path} ({padded_size} bytes)")
    print(f"Wrote {meta_path}")
    print()
    print("Example: write padded blob to NVMf target (striped across namespaces):")
    print(
        "  bin_striped_write --transport=rdma --traddr=HOST --trsvcid=PORT --nqn=NQN "
        f"--input={padded_path} --page-size={PAGE_SIZE} --iodepth=32"
    )
    print()
    print(f"Train with: train_gpt2_nvmf ... -e {meta_path} --traddr=... --trsvcid=... --nqn=...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
