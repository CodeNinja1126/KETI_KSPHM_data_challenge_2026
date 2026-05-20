from __future__ import annotations

import unittest

from modules import runner


class RunnerConfigTests(unittest.TestCase):
    def test_normalize_config_prefers_single_posthoc(self) -> None:
        cfg = runner.normalize_config({
            'base_model': 'conv1transformer',
            'features': ['csc_primary'],
            'stacker': None,
            'posthocs': ['online_floor', 'offline_floor'],
        })
        self.assertEqual(cfg['posthoc'], 'online_floor')
        self.assertNotIn('posthocs', cfg)

    def test_normalize_config_accepts_existing_single_posthoc(self) -> None:
        cfg = runner.normalize_config({
            'base_model': 'conv1transformer',
            'features': [],
            'stacker': None,
            'posthoc': 'offline_floor',
        })
        self.assertEqual(cfg['posthoc'], 'offline_floor')


if __name__ == '__main__':
    unittest.main()
