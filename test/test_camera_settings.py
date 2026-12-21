"""Verify fixed white balance and legacy depth-background compatibility.

验证固定白平衡设置，以及旧深度背景与新增色温记录的兼容性。
"""

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pyrealsense2 as rs

from background_model import BackgroundModel
from camera_settings import apply_camera_settings


class FakeSensor:
    def __init__(self):
        self.options = {rs.option.enable_auto_white_balance: 1, rs.option.white_balance: 4600}

    def supports(self, option):
        return True

    def get_option_range(self, option):
        return SimpleNamespace(min=2800, max=6500)

    def set_option(self, option, value):
        self.options[option] = value

    def get_option(self, option):
        return self.options[option]


class CameraSettingsTests(unittest.TestCase):
    def test_fixed_temperature_is_recorded_and_old_background_stays_usable(self):
        settings = json.loads((Path(__file__).resolve().parents[1] / 'background_config.json').read_text(encoding='utf-8'))
        color, depth = FakeSensor(), FakeSensor()
        device = SimpleNamespace(first_color_sensor=lambda: color, first_depth_sensor=lambda: depth)
        actual = apply_camera_settings(device, settings['camera'])
        self.assertEqual(actual['color']['auto_white_balance'], 0)
        self.assertEqual(actual['color']['white_balance_value'], 4000)
        legacy = {'color': {'auto_exposure': 0.0, 'exposure_value': 156.0},
                  'depth': {'auto_exposure': 0.0, 'exposure_value': 8500.0}}
        intr = {'fx': 120.0, 'fy': 120.0, 'ppx': 80.0, 'ppy': 60.0}
        model = BackgroundModel.build(np.full((30, 120, 160), 1000, np.uint16), 0.001,
                                      intr, settings['observation_pose'], 'camera', 'unused', settings, legacy)
        model.metadata['status'] = 'valid'
        self.assertEqual(model.check_context(settings['observation_pose'], 'camera', intr,
                                            0.001, 'unused', settings, actual), [])
        actual['depth']['exposure_value'] = 9000
        self.assertIn('相机曝光或增益设置变化', model.check_context(
            settings['observation_pose'], 'camera', intr, 0.001, 'unused', settings, actual))


if __name__ == '__main__':
    unittest.main()
