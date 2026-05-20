from __future__ import annotations

import unittest

from modules import registry


class RegistryImportTests(unittest.TestCase):
    def test_core_components_resolve(self) -> None:
        self.assertEqual(registry.load_base_model('conv1transformer').MODEL_ID, 'conv1transformer')
        self.assertEqual(registry.load_feature('csc_primary').FEATURE_ID, 'csc_primary')
        self.assertEqual(registry.load_stacker('huber').STACKER_ID, 'huber')
        self.assertEqual(registry.load_posthoc('online_floor').POSTHOC_ID, 'online_floor')

    def test_descriptions_exist_for_user_facing_components(self) -> None:
        rows = registry.describe_components(registry.FEATURES, registry.FEATURE_INFO)
        row_map = {key: (display, desc) for key, display, desc in rows}
        self.assertIn('csc_primary', row_map)
        self.assertTrue(row_map['csc_primary'][0])
        self.assertTrue(row_map['csc_primary'][1])


if __name__ == '__main__':
    unittest.main()
