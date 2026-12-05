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
            "src/common/queue.c",
            "src/common/transport-rdma.c",
            "src/common/utils.c",
            "src/common/slab.c",
            "src/host/admin_queue.c",
            "src/host/transport-rdma_admin.c",
            "src/cpu/transport-rdma_cpu.c",
        ]
        with tempfile.TemporaryDirectory(prefix="libgnor-host-test-") as tmp:
            executable = Path(tmp) / "host-queue-test"
            command = shlex.split(os.environ.get("CC", "cc")) + [
                "-std=gnu11", "-D_GNU_SOURCE", "-O2", "-Wall", "-Werror",
                "-Wstrict-prototypes", "-Wno-unused-result", "-Wno-format-truncation",
                "-fno-strict-aliasing", "-pthread", "-I", str(ROOT / "include"),
                *[str(ROOT / source) for source in sources], "-o", str(executable),
            ]
            built = subprocess.run(command, capture_output=True, text=True, timeout=60)
            self.assertEqual(built.returncode, 0, built.stdout + built.stderr)
            result = subprocess.run(
                [str(executable)], capture_output=True, text=True, timeout=15
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("worker tests passed", result.stdout)


if __name__ == "__main__":
    unittest.main()
