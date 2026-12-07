"""Manual notebook-support checks using small saved-result fixtures only.

Run: python -m unittest discover -s tests -p test_llm_colab.py -v
No LLM, simulator, training, or plotting is started by these checks.
"""

import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.llm_colab import completed_comparison, run_logged


def fixture(directory):
    settings = {'conditions': ['random', 'controller'], 'seeds': [42],
                'total_timesteps': 1200, 'eval_freq': 600}
    (directory / 'config.json').write_text(json.dumps({'settings': settings}))
    records = []
    for condition in settings['conditions']:
        run = {'status': 'complete', 'condition': condition, 'seed': 42, 'real_training_steps': 1200}
        records.append(run)
        target = directory / f'{condition}_seed42'
        target.mkdir()
        (target / 'run_summary.json').write_text(json.dumps(run))
        with (target / 'evaluations.csv').open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['real_steps', 'success_rate', 'mean_return'])
            writer.writerows([[0, 0, -50], [600, .5, -25], [1200, 1, -2]])
    comparison = {'status': 'complete', 'completed_runs': records}
    (directory / 'comparison_summary.json').write_text(json.dumps(comparison))
    return comparison


class ComparisonDisplayTests(unittest.TestCase):
    def test_complete_result_loads_only_the_configured_conditions(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root)
            _, _, runs = completed_comparison(root)
            self.assertEqual([(condition, seed) for condition, seed, _, _ in runs],
                             [('random', 42), ('controller', 42)])

    def test_failed_comparison_cannot_display_an_earlier_success(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = fixture(root)
            comparison['status'] = 'error'
            (root / 'comparison_summary.json').write_text(json.dumps(comparison))
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                completed_comparison(root)

    def test_duplicate_manifest_and_missing_checkpoints_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            comparison = fixture(root)
            path = root / 'comparison_summary.json'
            comparison['completed_runs'][1] = comparison['completed_runs'][0]
            path.write_text(json.dumps(comparison))
            with self.assertRaisesRegex(ValueError, 'manifest'):
                completed_comparison(root)
            comparison['completed_runs'][1] = {'condition': 'controller', 'seed': 42}
            path.write_text(json.dumps(comparison))
            (root / 'controller_seed42/evaluations.csv').write_text('real_steps,success_rate,mean_return\n0,0,-50\n')
            with self.assertRaisesRegex(ValueError, 'checkpoints'):
                completed_comparison(root)


class CommandRecordingTests(unittest.TestCase):
    def test_launch_failure_is_recorded_and_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log = root / 'command.log'
            with patch('src.llm_colab.subprocess.Popen', side_effect=FileNotFoundError('fixture')):
                with self.assertRaises(FileNotFoundError):
                    run_logged(['missing-fixture-command'], cwd=root, log_path=log)
            record = json.loads(log.with_suffix('.json').read_text())
            self.assertEqual(record['status'], 'error')
            self.assertEqual(record['error']['type'], 'FileNotFoundError')
            self.assertGreaterEqual(record['elapsed_seconds'], 0)
            with self.assertRaises(FileExistsError):
                run_logged(['replacement'], cwd=root, log_path=log)


if __name__ == '__main__':
    unittest.main()
