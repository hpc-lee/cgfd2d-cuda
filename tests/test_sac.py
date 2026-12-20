import os
import struct
import tempfile
import unittest

import numpy as np

from cgfd2d import sac


class TestSac(unittest.TestCase):
    def test_write_sac_header_and_data(self):
        trace = np.array([1.0, -2.0, 3.5], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "a.sac")
            sac.write_sac(path, trace, delta=0.002, stla=3000.0,
                          stel=-10.0)
            with open(path, "rb") as f:
                raw = f.read()
        self.assertEqual(len(raw), 632 + 3 * 4)
        floats = np.frombuffer(raw[:280], dtype="<f4")
        ints = np.frombuffer(raw[280:440], dtype="<i4")
        self.assertEqual(floats[0], np.float32(0.002))
        self.assertEqual(floats[5], 0.0)
        self.assertEqual(floats[6], np.float32(0.004))
        self.assertEqual(floats[31], np.float32(3000.0))
        self.assertEqual(floats[32], 0.0)
        self.assertEqual(floats[33], np.float32(-10.0))
        self.assertEqual(floats[34], np.float32(0.002))
        self.assertEqual(floats[35], 0.0)
        self.assertEqual(ints[6], 6)
        self.assertEqual(ints[9], 3)
        self.assertEqual(ints[15], 1)
        self.assertEqual(ints[35], 1)
        self.assertEqual(raw[440:448], b"-12345\x00\x00")
        self.assertEqual(raw[448:456], b"-12345  ")
        self.assertEqual(raw[456:464], b"\x00" * 8)
        self.assertEqual(raw[600:608], b"-12345\x00\x00")
        np.testing.assert_array_equal(
            np.frombuffer(raw[632:], dtype="<f4"), trace
        )


if __name__ == "__main__":
    unittest.main()
