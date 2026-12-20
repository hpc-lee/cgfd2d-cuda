import os
import tempfile
import unittest

import numpy as np

from cgfd2d import source_io


class TestSourceIO(unittest.TestCase):
    def test_parse_analytic(self):
        content = """event_test
1
0 1.2
2 0
1 0
4000 -1000
0.0 ricker_deriv 5 0.3 0 0 0 0 0 0 0 0
1e+10 1e+10 0
"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.src")
            with open(path, "w") as f:
                f.write(content)
            s = source_io.parse_source_file(path)
        self.assertEqual(s["evtnm"], "event_test")
        self.assertEqual(s["in_num_source"], 1)
        self.assertEqual(s["stf_given"], 0)
        self.assertEqual(s["cmp_type"], 2)
        self.assertEqual(s["is_coord"], 1)
        self.assertEqual(s["is_depth"], 0)
        rec = s["sources"][0]
        self.assertEqual(rec["x"], 4000.0)
        self.assertEqual(rec["z"], -1000.0)
        self.assertEqual(rec["wavelet_name"], "ricker_deriv")
        self.assertEqual(rec["coefs"][0], 5.0)
        self.assertEqual(rec["coefs"][1], float(np.float32(0.3)))
        self.assertEqual(rec["mxx"], np.float32(1e10))
        self.assertEqual(rec["mxz"], 0.0)

    def test_parse_discrete(self):
        content = """evt
1
1 0.5 3
1 0
1 0
10 -20
0.0
1 2
3 4
5 6
"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "d.src")
            with open(path, "w") as f:
                f.write(content)
            s = source_io.parse_source_file(path)
        self.assertEqual(s["stf_given"], 1)
        self.assertEqual(s["stf_dt"], 0.5)
        self.assertEqual(s["stf_nt"], 3)
        self.assertEqual(s["cmp_type"], 1)
        rec = s["sources"][0]
        np.testing.assert_array_equal(rec["f1"], [1.0, 3.0, 5.0])
        np.testing.assert_array_equal(rec["f3"], [2.0, 4.0, 6.0])

    def test_comments_skipped(self):
        content = """# comment
evt
# another
1
0 1.0
2 0
1 0
0 -100
0.0 ricker 5 0.2
1 1 0
"""
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "c.src")
            with open(path, "w") as f:
                f.write(content)
            s = source_io.parse_source_file(path)
        self.assertEqual(s["evtnm"], "evt")
        self.assertEqual(s["sources"][0]["coefs"][1], float(np.float32(0.2)))


if __name__ == "__main__":
    unittest.main()
