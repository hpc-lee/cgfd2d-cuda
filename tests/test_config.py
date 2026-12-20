import unittest

import numpy as np

from cgfd2d import config, solver


def _minimal_raw():
    return {
        "number_of_total_grid_points_x": 51,
        "number_of_total_grid_points_z": 31,
        "size_of_time_step": 0.001,
        "number_of_time_steps": 10,
        "#time_window_length": 0.5,
        "check_stability": 1,
        "boundary_x_left": {"cfspml": {"number_of_layers": 5,
                                      "alpha_max": 3.14,
                                      "beta_max": 2.0,
                                      "ref_vel": 3000.0}},
        "boundary_x_right": {"cfspml": {"number_of_layers": 5,
                                       "alpha_max": 3.14,
                                       "beta_max": 2.0,
                                       "ref_vel": 3000.0}},
        "boundary_z_bottom": {"cfspml": {"number_of_layers": 5,
                                        "alpha_max": 3.14,
                                        "beta_max": 2.0,
                                        "ref_vel": 3000.0}},
        "boundary_z_top": {"free": "timg"},
        "grid_generation_method": {
            "cartesian": {"origin": [0.0, -300.0], "inteval": [10.0, 10.0]}
        },
        "metric_calculation_method": {"calculate": 1},
        "medium": {
            "type": "elastic_iso",
            "input_way": "code",
            "equivalent_medium_method": "loc",
        },
        "in_source_file": "source.src",
        "in_station_file": "station.list",
        "output_dir": "out",
    }


class TestConfig(unittest.TestCase):
    def test_comment_keys_removed(self):
        raw = _minimal_raw()
        cfg = config.parse_config(raw)
        self.assertNotIn("#time_window_length", cfg["raw"])

    def test_basic_fields_and_time(self):
        raw = _minimal_raw()
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["ni"], 51)
        self.assertEqual(cfg["nk"], 31)
        self.assertEqual(cfg["number_of_time_steps"], 10)
        self.assertAlmostEqual(cfg["time_window_length"], 0.01, places=7)
        self.assertEqual(cfg["grid"]["method"], "cartesian")
        self.assertEqual(cfg["boundary"]["z_top"]["free_surf"], 1)
        self.assertEqual(cfg["boundary"]["x_left"]["pml"], 1)

    def test_time_from_window(self):
        raw = _minimal_raw()
        raw["size_of_time_step"] = -1.0
        raw["time_window_length"] = 0.1
        raw["number_of_time_steps"] = -1
        cfg = config.parse_config(raw)
        self.assertLess(cfg["size_of_time_step"], 0.0)
        self.assertAlmostEqual(cfg["time_window_length"], 0.1, places=7)

    def test_supported_media_types(self):
        raw = _minimal_raw()
        raw["medium"]["type"] = "elastic_vti"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["medium"]["kind"], 3)
        raw["medium"]["type"] = "elastic_aniso"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["medium"]["kind"], 4)
        raw["medium"]["type"] = "acoustic_iso"
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["medium"]["kind"], 1)
        raw["medium"]["type"] = "elastic_viscoelastic_iso"
        raw["visco_config"] = {
            "visco_type": "gmb",
            "Qs_freq": 1.0,
            "number_of_maxwell": 2,
            "refer_freq": 1.0,
            "min_freq": 0.2,
            "max_freq": 5.0,
        }
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["medium"]["kind"], 5)
        self.assertEqual(cfg["visco_config"]["kind"], 2)
        raw["visco_config"] = {
            "type": "graves_Qs",
            "Qs_freq": 1.0,
        }
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["visco_config"]["kind"], 1)
        raw["medium"]["type"] = "unknown_media"
        with self.assertRaises(ValueError):
            config.parse_config(raw)


    def test_gpu_one_based_receiver_and_snapshot_indices(self):
        raw = _minimal_raw()
        raw["receiver_line"] = [
            {"name": "l", "grid_index_start": [6, 16],
             "grid_index_incre": [10, 0], "grid_index_count": 4}
        ]
        raw["snapshot"] = [
            {"name": "s", "grid_index_start": [1, 1],
             "grid_index_count": [51, 31], "grid_index_incre": [1, 1]}
        ]
        cfg = config.parse_config(raw)
        self.assertEqual(cfg["receiver_lines"][0]["start_i"], 5)
        self.assertEqual(cfg["receiver_lines"][0]["start_k"], 15)
        self.assertEqual(cfg["snapshots"][0]["start_i"], 0)
        self.assertEqual(cfg["snapshots"][0]["start_k"], 0)

    def test_keep_three_digits(self):
        dt = np.float32(0.003064)
        self.assertEqual(solver._keep_three_digits(dt), np.float32(0.00306))


if __name__ == "__main__":
    unittest.main()
