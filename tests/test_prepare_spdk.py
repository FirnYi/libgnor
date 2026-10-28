"""Offline integration tests using real Git repositories and the actual RDMA patches."""
import itertools
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent
OPTIONS = ("--with-rdma-error-opcode", "--with-rdma-qpair-stats")


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], stderr=subprocess.PIPE).decode().strip()


def init(repo):
    repo.mkdir()
    git(repo, "init", "-q")
    git(repo, "config", "user.name", "SPDK preparation test")
    git(repo, "config", "user.email", "test@example.invalid")


def commit(repo):
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "fixture")
    return git(repo, "rev-parse", "HEAD")


class PrepareSPDK(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.storage = tempfile.TemporaryDirectory(prefix="test-prepare-spdk-")
        cls.tmp = Path(cls.storage.name)
        nested = cls.tmp / "nested-source"
        init(nested)
        (nested / "README").write_text("nested dependency\n")
        nested_sha = commit(nested)
        cls.source = cls.tmp / "source"
        init(cls.source)
        actual_base = (ROOT / "patches/spdk/BASE").read_text().strip()
        original = subprocess.check_output(["git", "-C", str(ROOT / "spdk"), "show", f"{actual_base}:lib/nvmf/rdma.c"])
        (cls.source / "lib/nvmf").mkdir(parents=True)
        (cls.source / "lib/nvmf/rdma.c").write_bytes(original)
        (cls.source / ".gitignore").write_text("build/\n")
        commit(cls.source)
        (cls.source / "README").write_text("unrelated tracked content\n")
        (cls.source / ".gitmodules").write_text(f'[submodule "dep"]\n path = dep\n url = {nested}\n')
        git(cls.source, "add", ".")
        git(cls.source, "update-index", "--add", "--cacheinfo", f"160000,{nested_sha},dep")
        git(cls.source, "commit", "-qm", "fixture with nested dependency")
        cls.base = git(cls.source, "rev-parse", "HEAD")

    @classmethod
    def tearDownClass(cls):
        cls.storage.cleanup()

    def setUp(self):
        self.work = Path(tempfile.mkdtemp(dir=self.tmp, prefix="case-"))
        self.root = self.work / "main"
        init(self.root)
        shutil.copytree(ROOT / "scripts", self.root / "scripts")
        shutil.copytree(ROOT / "patches", self.root / "patches")
        (self.root / "patches/spdk/BASE").write_text(self.base + "\n")
        (self.root / ".gitmodules").write_text(f'[submodule "spdk"]\n path = spdk\n url = {self.source}\n')
        git(self.root, "add", ".")
        git(self.root, "update-index", "--add", "--cacheinfo", f"160000,{self.base},spdk")
        self.spdk = self.root / "spdk"
        self.env = os.environ.copy()
        self.env["GIT_ALLOW_PROTOCOL"] = "file"
        self.env["GIT_TERMINAL_PROMPT"] = "0"

    def run_prepare(self, *args, success=True):
        result = subprocess.run([str(self.root / "scripts/prepare-spdk.sh"), *args], env=self.env,
                                cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def snapshot(self):
        return (git(self.spdk, "status", "--porcelain=v1", "--untracked-files=all"),
                git(self.spdk, "diff", "HEAD"), git(self.spdk, "diff", "--cached"),
                (self.spdk / "lib/nvmf/rdma.c").read_bytes())

    def test_four_combinations_and_repeat(self):
        for flags in itertools.product((False, True), repeat=2):
            with self.subTest(flags=flags):
                # Separate clean checkout for every combination.
                if self.spdk.exists():
                    shutil.rmtree(self.spdk)
                    modules = self.root / ".git/modules/spdk"
                    if modules.exists():
                        shutil.rmtree(modules)
                selected = [option for option, enabled in zip(OPTIONS, flags) if enabled]
                self.run_prepare(*selected)
                before = self.snapshot()
                self.run_prepare(*selected)
                self.run_prepare(*selected, "--check")
                self.assertEqual(before, self.snapshot())
                self.assertTrue((self.spdk / "dep/README").exists())
                self.assertEqual(git(self.spdk, "diff", "--cached"), "")
                content = (self.spdk / "lib/nvmf/rdma.c").read_text()
                self.assertIn("use_fallback", content)
                self.assertEqual("opcode_text" in content, flags[0])
                self.assertEqual("MiB/s" in content, flags[1])

    def test_append_optional_then_refuse_removal(self):
        self.run_prepare("--skip-submodules")
        self.run_prepare(OPTIONS[1], "--skip-submodules")
        self.run_prepare(*OPTIONS, "--skip-submodules")
        before = self.snapshot()
        self.assertIn("remove", self.run_prepare("--skip-submodules", success=False))
        self.assertEqual(before, self.snapshot())

    def test_check_does_not_initialize(self):
        self.run_prepare("--check", success=False)
        self.assertFalse(self.spdk.exists())

    def test_check_does_not_apply(self):
        subprocess.run(["git", "-C", str(self.root), "submodule", "update", "--init", "spdk"],
                       env=self.env, check=True, capture_output=True)
        before = self.snapshot()
        self.run_prepare("--check", success=False)
        self.assertEqual(before, self.snapshot())

    def test_refuse_local_edits(self):
        self.run_prepare("--skip-submodules")
        (self.spdk / "README").write_text("keep my edit\n")
        before = self.snapshot()
        self.run_prepare(*OPTIONS, "--skip-submodules", success=False)
        self.assertEqual(before, self.snapshot())
        self.assertEqual((self.spdk / "README").read_text(), "keep my edit\n")

    def test_refuse_staged_changes(self):
        self.run_prepare("--skip-submodules")
        git(self.spdk, "add", "lib/nvmf/rdma.c")
        before = self.snapshot()
        self.run_prepare("--skip-submodules", success=False)
        self.assertEqual(before, self.snapshot())

    def test_refuse_untracked_but_allow_ignored_builds(self):
        self.run_prepare("--skip-submodules")
        (self.spdk / "build").mkdir()
        (self.spdk / "build/output").write_text("ignored build result")
        self.run_prepare("--skip-submodules")
        (self.spdk / "local-note").write_text("keep me")
        self.run_prepare("--skip-submodules", success=False)
        self.assertEqual((self.spdk / "local-note").read_text(), "keep me")

    def test_refuse_wrong_head(self):
        self.run_prepare("--skip-submodules")
        # Discard only this test's generated patch in its disposable fixture.
        git(self.spdk, "restore", "lib/nvmf/rdma.c")
        git(self.spdk, "checkout", "--detach", "HEAD^")
        head = git(self.spdk, "rev-parse", "HEAD")
        self.assertIn("HEAD mismatch", self.run_prepare("--skip-submodules", success=False))
        self.assertEqual(head, git(self.spdk, "rev-parse", "HEAD"))

    def test_refuse_partial_patch(self):
        self.run_prepare("--skip-submodules")
        source = self.spdk / "lib/nvmf/rdma.c"
        source.write_text(source.read_text().replace("\tbool\t\t\t\tuse_fallback = false;\n", ""))
        before = self.snapshot()
        self.run_prepare("--skip-submodules", success=False)
        self.assertEqual(before, self.snapshot())

    def test_refuse_dirty_nested_dependency(self):
        self.run_prepare()
        (self.spdk / "dep/README").write_text("local dependency edit\n")
        self.assertIn("Nested submodule", self.run_prepare(*OPTIONS, success=False))
        self.assertEqual((self.spdk / "dep/README").read_text(), "local dependency edit\n")

    def test_refuse_occupied_uninitialized_path(self):
        self.spdk.mkdir()
        (self.spdk / "local-note").write_text("keep me")
        self.run_prepare(success=False)
        self.assertEqual((self.spdk / "local-note").read_text(), "keep me")

    def test_refuse_gitlink_mismatch(self):
        (self.root / "patches/spdk/BASE").write_text("0" * 40 + "\n")
        self.assertIn("gitlink", self.run_prepare(success=False))
        self.assertFalse(self.spdk.exists())

    def test_bad_later_patch_does_not_apply_first_patch(self):
        patch = self.root / "patches/spdk/0003-nvmf-rdma-qpair-stats.patch"
        patch.write_text("invalid patch\n")
        self.run_prepare(*OPTIONS, "--skip-submodules", success=False)
        self.assertEqual(git(self.spdk, "diff"), "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
