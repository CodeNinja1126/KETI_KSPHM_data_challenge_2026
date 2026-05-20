from __future__ import annotations

import unittest

import main


class MainCliTests(unittest.TestCase):
    def test_legacy_default_command_is_run(self) -> None:
        args = main._parse_args([])
        self.assertEqual(args.command, 'run')
        self.assertEqual(args.preset, 'default')

    def test_train_command_parses_weight_controls(self) -> None:
        args = main._parse_args([
            'train',
            '--base-source', 'train',
            '--weights-dir', 'outputs/weights/custom',
            '--posthoc', 'offline_floor',
        ])
        self.assertEqual(args.command, 'train')
        self.assertEqual(args.base_source, 'train')
        self.assertEqual(args.weights_dir, 'outputs/weights/custom')
        self.assertEqual(args.posthoc, 'offline_floor')


if __name__ == '__main__':
    unittest.main()
