"""Guard against validating a stale compiled extension."""

from __future__ import annotations

from pathlib import Path
import unittest

import cgfd2d._cuda as core


class TestBuildFreshness(unittest.TestCase):
    def test_extension_is_not_older_than_cpp_sources(self):
        repo = Path(__file__).resolve().parents[1]
        src = repo / "src_cuda"
        ext = Path(core.__file__).resolve()
        if not src.is_dir() or repo not in ext.parents:
            self.skipTest("in-place build not used")
        ext_time = ext.stat().st_mtime
        newer = [
            str(p.relative_to(repo))
            for p in src.rglob("*")
            if p.is_file() and p.stat().st_mtime > ext_time
        ]
        self.assertEqual(
            newer, [],
            "C++ extension is older than src_cuda sources; rebuild with "
            "`python3 setup.py build_ext --inplace` before validating; "
            "拉取代码后出现此错误必须重新编译",
        )


if __name__ == "__main__":
    unittest.main()
