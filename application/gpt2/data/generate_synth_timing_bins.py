#!/usr/bin/env python3
"""
Generate synthetic .bin token files compatible with train_gpt2_simple.cu DataLoader.

Layout (must match HEADER_SIZE 256 in train_gpt2_simple.cu):
  - 256 x int32 LE: header[0]=20240520, header[1]=1, header[2]=ntok, rest zeros
  - ntok x uint16 LE: token ids in [0, vocab_max)

For B=32, T=1024 you need ntok >= B*T+1 (32769) so each fread of B*T+1 tokens succeeds.

Uses only the Python standard library (no numpy).
"""

from __future__ import annotations

import argparse
import os
import random
import struct
import sys

MAGIC = 20240520
VERSION = 1
HEADER_INTS = 256
HEADER_BYTES = HEADER_INTS * 4
MIN_NTOK_FOR_BT = 32 * 1024 + 1  # B*T+1 at default B,T


def write_bin(path: str, ntok: int, vocab_max: int, seed: int, chunk_tokens: int) -> None:
    if ntok < 1:
        raise ValueError("ntok must be >= 1")
    if vocab_max < 1 or vocab_max > 65536:
        raise ValueError("vocab_max must be in 1..65536 (uint16 payload)")
    expected_size = HEADER_BYTES + ntok * 2

    header = [0] * HEADER_INTS
    header[0] = MAGIC
    header[1] = VERSION
    header[2] = int(ntok)
    if header[2] != ntok:
        raise ValueError("ntok too large for int32 header[2]")

    rng = random.Random(seed)
    tmp = path + ".tmp"
    try:
        with open(tmp, "wb", buffering=1024 * 1024) as f:
            f.write(struct.pack("<" + "i" * HEADER_INTS, *header))
            remaining = ntok
            while remaining > 0:
                take = min(remaining, chunk_tokens)
                raw = rng.randbytes(2 * take)
                out = bytearray(2 * take)
                for i in range(take):
                    j = 2 * i
                    w = raw[j] | (raw[j + 1] << 8)
                    v = w % vocab_max
                    out[j] = v & 0xFF
                    out[j + 1] = (v >> 8) & 0xFF
                f.write(out)
                remaining -= take
        if os.path.getsize(tmp) != expected_size:
            raise RuntimeError(
                f"size mismatch: got {os.path.getsize(tmp)} expected {expected_size}"
            )
        os.replace(tmp, path)
    finally:
        if os.path.isfile(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    here = os.path.dirname(os.path.abspath(__file__))
    p.add_argument(
        "--out-train",
        default=os.path.join(here, "synth_timing_train.bin"),
        help="output path for training tokens",
    )
    p.add_argument(
        "--out-val",
        default=os.path.join(here, "synth_timing_val.bin"),
        help="output path for validation tokens",
    )
    p.add_argument(
        "--train-ntok",
        type=int,
        default=4_194_3040,
        help="number of tokens in train file (default 40Mi)",
    )
    p.add_argument(
        "--val-ntok",
        type=int,
        default=1_048_5760,
        help="number of tokens in val file (default 10Mi)",
    )
    p.add_argument(
        "--vocab-max",
        type=int,
        default=50257,
        help="exclusive upper bound for token ids (GPT-2 vocab size)",
    )
    p.add_argument("--seed", type=int, default=0, help="RNG seed (train uses seed, val uses seed+1)")
    p.add_argument(
        "--chunk-tokens",
        type=int,
        default=1_048_576,
        help="tokens per write chunk to limit peak memory",
    )
    args = p.parse_args()

    if sys.version_info < (3, 9):
        print("Python 3.9+ required (random.Random.randbytes).", file=sys.stderr)
        return 1

    for label, path, ntok, seed_off in (
        ("train", args.out_train, args.train_ntok, 0),
        ("val", args.out_val, args.val_ntok, 1),
    ):
        if ntok < MIN_NTOK_FOR_BT:
            print(
                f"warning: {label} ntok={ntok} < {MIN_NTOK_FOR_BT} (B=32,T=1024 needs B*T+1); "
                f"DataLoader may fail or assert.",
                file=sys.stderr,
            )
        print(f"writing {label}: ntok={ntok} -> {path}")
        write_bin(path, ntok, args.vocab_max, args.seed + seed_off, args.chunk_tokens)

    print("done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
