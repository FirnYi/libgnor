"""Host queue regression tests; needs a C compiler and RDMA headers, no hardware."""
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent


class HostQueueSplit(unittest.TestCase):
    def test_host_queue_split(self):
        sources = [
            "tests/test_host_queue_split.c",
            "src/core/queue.c", "src/admin/queue.c",
            "src/transport/rdma/dispatch.c",
            "src/util/utils.c",
            "src/util/slab.c",
            "src/admin/keepalive.c",
            "src/transport/rdma/admin.c",
            "src/core/channel.c",
            "src/core/ctrl.c",
        ]
        self.run_c_test(sources, [], "worker tests passed")

    def test_admin_verbs(self):
        self.run_c_test([
            "tests/test_admin_verbs.c", "src/core/queue.c", "src/admin/queue.c",
            "src/transport/rdma/verbs.c", "src/util/utils.c",
            "src/util/slab.c", "src/util/buddy.c",
        ], ["-lrdmacm", "-libverbs"], "keep-alive passed")

    def run_c_test(self, sources, libraries, expected):
        with tempfile.TemporaryDirectory(prefix="libgnor-host-test-") as tmp:
            executable = Path(tmp) / "host-queue-test"
            command = shlex.split(os.environ.get("CC", "cc")) + [
                "-std=gnu11", "-D_GNU_SOURCE", "-O2", "-Wall", "-Werror",
                "-Wstrict-prototypes", "-Wno-unused-result", "-Wno-format-truncation",
                "-fno-strict-aliasing", "-pthread", "-I", str(ROOT / "include"),
                *[str(ROOT / source) for source in sources], *libraries, "-o", str(executable),
            ]
            built = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            result = subprocess.run(
                [str(executable)], capture_output=True, text=True, timeout=15
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn(expected, result.stdout)


if __name__ == "__main__":
    unittest.main()
