"""Check public host and private C headers without CUDA/DOCA include paths."""
import os
from pathlib import Path
import shlex
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent


class HeaderBoundaries(unittest.TestCase):
    def compile_header(self, header, language="c", extra=""):
        compiler = shlex.split(os.environ.get("CXX" if language == "c++" else "CC",
                                             "c++" if language == "c++" else "cc"))
        standard = "gnu++11" if language == "c++" else "gnu11"
        source = f'#include "{header}"\n#include "{header}"\n{extra}\n'
        result = subprocess.run(
            compiler + [f"-std={standard}", "-D_GNU_SOURCE", "-Wall", "-Werror",
                        "-I", str(ROOT / "include"), "-x", language, "-fsyntax-only", "-"],
            input=source, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_host_api_without_gpu_sdk(self):
        # The descriptor is opaque to ordinary host code; the getter is still callable.
        for language in ("c", "c++"):
            with self.subTest(language=language):
                self.compile_header("libgnor/gnor_host.h", language, """
int (*get_descriptor)(gnor_channel_t, struct gnor_gpu_channel_desc *) =
    gnor_gpu_get_channel_desc;
""")

    def test_internal_c_headers_are_self_contained(self):
        for header in sorted((ROOT / "include/internal").rglob("*.h")):
            with self.subTest(header=header.relative_to(ROOT)):
                self.compile_header(header.relative_to(ROOT / "include"))


if __name__ == "__main__":
    unittest.main()
