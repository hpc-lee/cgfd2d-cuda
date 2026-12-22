import json
import os
import tempfile
import unittest

from cgfd2d.io.station import parse_station_file


def _parse(raw):
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "station.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(raw, f)
        return parse_station_file(path)


class TestStationIO(unittest.TestCase):
    def test_parse_physical(self):
        stations = _parse({
            "coordinate_type": "physical",
                "stations": [
                {"name": "sta1", "x": 250.0, "z": -10.0},
                {"name": "sta2", "x": 150.0, "z": -20.0},
            ],
        })
        self.assertEqual(len(stations), 2)
        self.assertEqual(stations[0]["name"], "sta1")
        self.assertEqual(stations[0]["is_coord"], 1)
        self.assertEqual(stations[1]["x"], 150.0)
        self.assertEqual(stations[1]["z"], -20.0)

    def test_depth_from_surface_field_is_rejected(self):
        with self.assertRaises(ValueError) as cm:
            _parse({
                "coordinate_type": "physical",
                "depth_from_surface": False,
                "stations": [{"name": "sta1", "x": 250.0, "z": 10.0}],
            })
        self.assertIn("depth_from_surface", str(cm.exception))
        self.assertIn("unsupported field", str(cm.exception))

    def test_parse_index_without_depth_flag(self):
        stations = _parse({
            "coordinate_type": "index",
                "stations": [{"name": "sta1", "x": 3, "z": 5}],
        })
        self.assertEqual(stations[0]["is_coord"], 0)

    def test_invalid_station_file(self):
        with self.assertRaises(ValueError) as cm:
            _parse({
                "coordinate_type": "physical",
                "stations": [
                    {"name": "sta1", "x": 1.0, "z": 2.0},
                    {"name": "sta1", "x": 3.0, "z": 4.0},
                ],
            })
        self.assertIn("duplicate station name", str(cm.exception))

        with self.assertRaises(ValueError) as cm:
            _parse({
                "coordinate_type": "physical",
                "depth_from_surface": "yes",
                "stations": [{"name": "sta1", "x": 1.0, "z": 2.0}],
            })
        self.assertIn("depth_from_surface", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
