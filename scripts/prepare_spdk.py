#!/usr/bin/env python3
"""Prepare the pinned SPDK target without resetting or hiding local changes."""

import argparse
import fcntl
import itertools
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
PATCHES = ROOT / "patches" / "spdk"
SPDK = ROOT / "spdk"


class PreparationError(Exception):
    pass


def git(repo, *args, env=None):
    result = subprocess.run(
        ["git", "-C", str(repo), *map(str, args)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise PreparationError(result.stderr.decode(errors="replace").strip())
    return result.stdout


def text(repo, *args, env=None):
    return git(repo, *args, env=env).decode().strip()


def series(relative):
    names = []
    for line in (PATCHES / relative).read_text().splitlines():
        name = line.split("#", 1)[0].strip()
        if not name:
            continue
        if Path(name).name != name or not name.endswith(".patch"):
            raise PreparationError(f"Invalid patch name in {relative}: {name}")
        if not (PATCHES / name).is_file():
            raise PreparationError(f"Missing patch: {name}")
        names.append(name)
    if not names:
        raise PreparationError(f"Empty patch series: {relative}")
    return tuple(names)


def own_checkout(repo):
    return (repo / ".git").exists() and Path(text(repo, "rev-parse", "--show-toplevel")).resolve() == repo.resolve()


def check_nested(repo):
    """Never let recursive submodule update overwrite a checkout or local files."""
    for record in git(repo, "ls-files", "--stage", "-z").split(b"\0"):
        if not record:
            continue
        metadata, raw_path = record.split(b"\t", 1)
        mode, sha, stage = metadata.decode().split()
        if mode != "160000":
            continue
        child = repo / os.fsdecode(raw_path)
        if own_checkout(child):
            if text(child, "rev-parse", "HEAD") != sha:
                raise PreparationError(f"Nested submodule has a different HEAD: {child}")
            if text(child, "status", "--porcelain=v1", "--untracked-files=all", "--ignore-submodules=none"):
                raise PreparationError(f"Nested submodule has local changes: {child}")
            check_nested(child)
        elif child.exists() and (not child.is_dir() or any(child.iterdir())):
            raise PreparationError(f"Uninitialized submodule path is not empty: {child}")


def prepare(args):
    base = (PATCHES / "BASE").read_text().strip()
    if not re.fullmatch(r"[0-9a-f]{40}", base):
        raise PreparationError("patches/spdk/BASE must contain one full commit SHA")
    entry = text(ROOT, "ls-files", "--stage", "--", "spdk")
    if entry != f"160000 {base} 0\tspdk":
        raise PreparationError("The main repository's spdk gitlink does not match patches/spdk/BASE")
    required = series("series")
    optional = [series("optional/rdma-error-opcode.series"), series("optional/rdma-qpair-stats.series")]
    all_names = required + tuple(itertools.chain.from_iterable(optional))
    if len(set(all_names)) != len(all_names):
        raise PreparationError("Patch names must be unique across series")
    selected = required + (optional[0] if args.with_rdma_error_opcode else ()) + (optional[1] if args.with_rdma_qpair_stats else ())
    print(f"SPDK base: {base}", flush=True)
    print("Selected patches:\n  " + "\n  ".join(selected), flush=True)

    if not own_checkout(SPDK):
        if args.check:
            raise PreparationError("SPDK is not initialized; run without --check first")
        if SPDK.exists() and (not SPDK.is_dir() or any(SPDK.iterdir())):
            raise PreparationError("spdk/ is not an empty submodule checkout; preserve it before initializing")
        git(ROOT, "submodule", "update", "--init", "--", "spdk")
    actual_head = text(SPDK, "rev-parse", "HEAD")
    if actual_head != base:
        raise PreparationError(f"SPDK HEAD mismatch: expected {base}, found {actual_head}; no checkout/reset performed")
    if text(SPDK, "diff", "--cached", "--name-only", base, "--"):
        raise PreparationError("SPDK has staged changes; preserve/unstage them before preparation")
    if text(SPDK, "ls-files", "--others", "--exclude-standard"):
        raise PreparationError("SPDK has untracked files; preserve them before preparation (ignored build outputs are allowed)")
    check_nested(SPDK)
    # Honor neither assume-unchanged nor sparse checkout when comparing local content.
    flags = git(SPDK, "ls-files", "-v", "-z").split(b"\0")
    if any(row and (row[:1].islower() or row[:1] == b"S") for row in flags):
        raise PreparationError("SPDK uses assume-unchanged/skip-worktree flags; clear them before preparation")

    # Materialize expected trees only in an alternate index. The real index stays clean.
    combinations = [()] + [required + (optional[0] if a else ()) + (optional[1] if b else ())
                            for a, b in itertools.product((False, True), repeat=2)]
    with tempfile.TemporaryDirectory(prefix="libgnor-spdk-") as tmp:
        env = os.environ.copy()
        env["GIT_INDEX_FILE"] = str(Path(tmp) / "index")
        trees = {}
        for combination in combinations:
            git(SPDK, "read-tree", base, env=env)
            if combination:
                git(SPDK, "apply", "--cached", "--whitespace=error", *[PATCHES / p for p in combination], env=env)
            trees[combination] = text(SPDK, "write-tree", env=env)
        git(SPDK, "read-tree", base, env=env)
        git(SPDK, "add", "-u", "--", ".", env=env)
        actual_tree = text(SPDK, "write-tree", env=env)
        existing = next((c for c, tree in trees.items() if tree == actual_tree), None)
        if existing is None:
            raise PreparationError("SPDK differs from every supported complete patch combination; local or partial edits were left untouched")
        if not set(existing).issubset(selected):
            raise PreparationError("Requested options would remove an applied optional patch; use a fresh checkout with the desired options")
        missing = [PATCHES / p for p in selected if p not in existing]
        if missing:
            git(SPDK, "apply", "--check", "--whitespace=error", *missing)
        if args.check:
            if missing:
                raise PreparationError("Selected patches are not fully applied; run without --check")
            print("Verified: complete selected patch combination; no checkout or dependency update performed.")
            return
        # Fetch dependencies only after all parent/nested worktree and patch checks pass.
        if not args.skip_submodules:
            git(SPDK, "submodule", "update", "--init", "--recursive")
        if missing:
            git(SPDK, "apply", "--whitespace=error", *missing)
        git(SPDK, "read-tree", base, env=env)
        git(SPDK, "add", "-u", "--", ".", env=env)
        if text(SPDK, "write-tree", env=env) != trees[selected]:
            raise PreparationError("Post-application verification failed; worktree preserved for inspection")
    print("Ready: " + ("applied selected patches." if missing else "selected patches already applied."))
    if args.skip_submodules:
        print("Nested dependency initialization skipped; this does not verify build readiness.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--with-rdma-error-opcode", action="store_true", help="include opcode in RDMA error logs")
    parser.add_argument("--with-rdma-qpair-stats", action="store_true", help="enable IO qpair throughput and stage timing instrumentation")
    parser.add_argument("--skip-submodules", action="store_true", help="skip SPDK nested dependency initialization (offline patch checks)")
    parser.add_argument("--check", action="store_true", help="verify selected patches are already applied; do not fetch or change working files")
    args = parser.parse_args()
    try:
        # Serialize invocations for this main checkout; this does not lock out editors.
        lock_path = Path(text(ROOT, "rev-parse", "--git-path", "prepare-spdk.lock"))
        if not lock_path.is_absolute():
            lock_path = ROOT / lock_path
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            prepare(args)
    except (PreparationError, OSError, ValueError) as exc:
        print(f"prepare-spdk: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
