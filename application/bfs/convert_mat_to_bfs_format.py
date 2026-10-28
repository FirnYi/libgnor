#!/usr/bin/env python3
"""
Convert MATLAB v7.3 sparse adjacency matrix (.mat) to BFS binary format.

Output format expected by application/bfs/origin/main.cu:
  - <prefix>.col:
      uint64[0] = vertex_count_plus_one
      uint64[1] = type_tag (unused, write 0)
      uint64[2:] = CSR indptr array of length vertex_count + 1
  - <prefix>.dst:
      uint64[0] = edge_count
      uint64[1] = type_tag (unused, write 0)
      uint64[2:] = CSR indices array of length edge_count
      plus 4KB padding bytes (to match loader behavior)
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csc_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert MATLAB v7.3 sparse matrix to BFS .col/.dst files."
    )
    parser.add_argument(
        "-i",
        "--input",
        required=True,
        help="Input MATLAB v7.3 .mat file path.",
    )
    parser.add_argument(
        "-o",
        "--output-prefix",
        default=None,
        help="Output file prefix (without extension). Default: input path without suffix.",
    )
    parser.add_argument(
        "--matrix-path",
        default="Problem/A",
        help="HDF5 path to sparse matrix group containing data/ir/jc datasets.",
    )
    parser.add_argument(
        "--transpose",
        action="store_true",
        help="Use A^T before converting (if you need reverse edge direction).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only inspect/validate and print stats; do not write files.",
    )
    return parser.parse_args()


def read_csc_from_mat(mat_path: Path, matrix_path: str) -> tuple[np.ndarray, np.ndarray, int]:
    with h5py.File(mat_path, "r") as f:
        if matrix_path not in f:
            raise KeyError(
                f"Matrix path '{matrix_path}' not found in {mat_path}. "
                f"Available top-level keys: {list(f.keys())}"
            )

        g = f[matrix_path]
        for required in ("ir", "jc"):
            if required not in g:
                raise KeyError(f"Dataset '{matrix_path}/{required}' not found.")

        ir = g["ir"][:].astype(np.int64, copy=False)
        jc = g["jc"][:].astype(np.int64, copy=False)

    if jc.ndim != 1 or ir.ndim != 1:
        raise ValueError("Expected 1D 'ir' and 'jc' datasets.")
    if jc.size < 2:
        raise ValueError("'jc' must have at least 2 elements.")
    if jc[0] != 0:
        raise ValueError(f"Expected jc[0] == 0, got {jc[0]}")
    if np.any(jc[1:] < jc[:-1]):
        raise ValueError("'jc' must be non-decreasing.")
    if jc[-1] != ir.size:
        raise ValueError(f"Expected jc[-1] == len(ir), got {jc[-1]} vs {ir.size}")

    n = int(jc.size - 1)
    if ir.size > 0:
        ir_min = int(ir.min())
        ir_max = int(ir.max())
        if ir_min < 0 or ir_max >= n:
            raise ValueError(f"Row index out of range: min={ir_min}, max={ir_max}, n={n}")

    return ir, jc, n


def write_col(col_path: Path, indptr_u64: np.ndarray, n_vertices: int) -> None:
    header = np.array([n_vertices + 1, 0], dtype=np.uint64)
    with open(col_path, "wb") as f:
        header.tofile(f)
        indptr_u64.tofile(f)


def write_dst(dst_path: Path, indices_u64: np.ndarray) -> None:
    edge_count = int(indices_u64.size)
    header = np.array([edge_count, 0], dtype=np.uint64)

    # main.cu always reads extra bytes to 4KB boundary (and adds one full page when aligned)
    edge_bytes = edge_count * np.dtype(np.uint64).itemsize
    pad_bytes = 4096 - (edge_bytes & 0xFFF)
    if pad_bytes == 0:
        pad_bytes = 4096

    with open(dst_path, "wb") as f:
        header.tofile(f)
        indices_u64.tofile(f)
        f.write(b"\x00" * pad_bytes)


def main() -> int:
    args = parse_args()
    in_path = Path(args.input).resolve()
    if not in_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {in_path}")

    out_prefix = (
        Path(args.output_prefix).resolve()
        if args.output_prefix
        else in_path.with_suffix("")
    )
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] input: {in_path}")
    print(f"[INFO] matrix path: {args.matrix_path}")
    ir, jc, n = read_csc_from_mat(in_path, args.matrix_path)
    nnz = int(ir.size)
    print(f"[INFO] vertices: {n}, edges(nnz): {nnz}")

    csc = csc_matrix((np.ones(nnz, dtype=np.uint8), ir, jc), shape=(n, n), copy=False)
    csr = csc.transpose().tocsr() if args.transpose else csc.tocsr()
    csr.sort_indices()

    indptr_u64 = csr.indptr.astype(np.uint64, copy=False)
    indices_u64 = csr.indices.astype(np.uint64, copy=False)

    if args.dry_run:
        print("[INFO] dry-run: no files written.")
        print(f"[INFO] would write: {out_prefix}.col and {out_prefix}.dst")
        return 0

    col_path = out_prefix.with_suffix(".col")
    dst_path = out_prefix.with_suffix(".dst")
    write_col(col_path, indptr_u64, n)
    write_dst(dst_path, indices_u64)

    print(f"[OK] wrote {col_path}")
    print(f"[OK] wrote {dst_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
