#!/usr/bin/env python3
"""
Generate legal GPT-2 bf16 checkpoint files compatible with:
  application/gpt2/origin/gpt2_train_disk_io.cu::gpt2_build_from_checkpoint()

This repo currently doesn't ship a ready-made generator (and this environment
may not have numpy/torch), so we compile and run a small C++ generator.

Example:
  python3 application/gpt2/data/generate_gpt2_bf16_models.py \
    --out-dir application/gpt2/data \
    --depths 24,36,48 \
    --seed 42
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys


def compile_generator(cpp_path: str, exe_path: str) -> None:
    os.makedirs(os.path.dirname(exe_path), exist_ok=True)
    cmd = [
        "g++",
        "-O3",
        "-std=c++17",
        "-o",
        exe_path,
        cpp_path,
    ]
    print("Compiling:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=os.path.join(here), help="Where to write *.bin files")
    parser.add_argument("--depths", default="24,36,48", help="Comma-separated GPT-2 depths, e.g. 24,36,48")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed")
    parser.add_argument("--chunk-elems", type=int, default=1 << 20, help="Write chunk size (bf16 elements)")
    args = parser.parse_args()

    cpp_path = os.path.join(here, "generate_gpt2_bf16_models.cpp")
    exe_path = os.path.join(here, "generate_gpt2_bf16_models")

    if (not os.path.isfile(exe_path)) or (os.path.getmtime(cpp_path) > os.path.getmtime(exe_path)):
        compile_generator(cpp_path, exe_path)

    os.makedirs(args.out_dir, exist_ok=True)
    cmd = [
        exe_path,
        "--out-dir",
        os.path.abspath(args.out_dir),
        "--depths",
        args.depths,
        "--seed",
        str(args.seed),
        "--chunk-elems",
        str(args.chunk_elems),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

