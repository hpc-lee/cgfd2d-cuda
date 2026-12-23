import os
import tempfile
import unittest

from cgfd2d.io.source import parse_source_file
from cgfd2d.io.station import parse_station_file
from preprocess.prep_source import gen_source
from preprocess.prep_station import gen_station


class TestPrepSourceStation(unittest.TestCase):
    def test_source_script_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "source.json")
            rc = gen_source.main(["--output", path])
            self.assertEqual(rc, 0)
            parsed = parse_source_file(path)
        self.assertEqual(parsed.evtnm, "event_example")
        self.assertEqual(parsed.cmp_type, 2)
        self.assertEqual(parsed.stf_given, 0)
        self.assertEqual(len(parsed.sources), 1)
        src = parsed.sources[0]
        self.assertAlmostEqual(float(src["x"]), 300.0, places=4)
        self.assertAlmostEqual(float(src["z"]), -100.0, places=4)
        self.assertEqual(src["wavelet_name"], "ricker")
        self.assertAlmostEqual(float(src["coefs"][0]), 5.0, places=5)
        self.assertAlmostEqual(float(src["coefs"][1]), 0.08, places=6)
        self.assertAlmostEqual(float(src["mxx"]), 1.0e10, delta=1.0e3)
        self.assertAlmostEqual(float(src["mzz"]), 1.0e10, delta=1.0e3)

    def test_station_script_writes_valid_json(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "station.json")
            rc = gen_station.main(["--output", path])
            self.assertEqual(rc, 0)
            stations = parse_station_file(path)
        self.assertEqual(len(stations), 5)
        self.assertEqual(stations[0]["name"], "recv01")
        self.assertEqual(stations[-1]["name"], "recv05")
        self.assertAlmostEqual(stations[0]["x"], 340.0, places=4)
        self.assertAlmostEqual(stations[-1]["x"], 460.0, places=4)
        self.assertAlmostEqual(stations[0]["z"], -100.0, places=4)

if __name__ == "__main__":
    unittest.main()
