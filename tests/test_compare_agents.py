"""Unit tests for experiments/compare_agents.py (TV3 - Day 3)."""
import csv
from pathlib import Path
import tempfile
import unittest

from experiments.compare_agents import (
    compare_reports,
    export_comparison_chart,
    export_comparison_csv,
    format_markdown_table,
    summarize_episodes,
)


class CompareAgentsTests(unittest.TestCase):
    def test_summarize_episodes_handles_normal_partial_and_empty(self):
        self.assertEqual(
            summarize_episodes([]),
            {
                'episodes': 0,
                'success_rate': 0.0,
                'mean_reward': 0.0,
                'mean_steps': 0.0,
                'mean_steps_successful': None,
            },
        )

        partial = [
            {'map': 'warehouse_a', 'success': True, 'steps': 14, 'total_reward': 12.0},
            {'map': 'warehouse_a', 'success': False, 'steps': 100, 'total_reward': -10.0},
        ]
        stats = summarize_episodes(partial)
        self.assertEqual(stats['episodes'], 2)
        self.assertAlmostEqual(stats['success_rate'], 0.5)
        self.assertAlmostEqual(stats['mean_reward'], 1.0)
        self.assertAlmostEqual(stats['mean_steps'], 57.0)
        self.assertAlmostEqual(stats['mean_steps_successful'], 14.0)

        all_fail = [{'map': 'warehouse_a', 'success': False, 'steps': 100, 'total_reward': -5.0}]
        self.assertIsNone(summarize_episodes(all_fail)['mean_steps_successful'])

    def test_compare_reports_overall_per_map_and_deltas(self):
        baseline = {
            'maps': ['warehouse_a', 'warehouse_b'],
            'slip_probability': 0.2,
            'results': [
                {'map': 'warehouse_a', 'seed': 0, 'success': True, 'steps': 18, 'total_reward': 11.0},
                {'map': 'warehouse_b', 'seed': 0, 'success': True, 'steps': 20, 'total_reward': 10.5},
            ],
        }
        improved = {
            'maps': ['warehouse_a', 'warehouse_b'],
            'slip_probability': 0.2,
            'results': [
                {'map': 'warehouse_a', 'seed': 0, 'success': True, 'steps': 16, 'total_reward': 11.8},
                {'map': 'warehouse_b', 'seed': 0, 'success': True, 'steps': 20, 'total_reward': 10.9},
            ],
        }

        comp = compare_reports(baseline, improved)
        self.assertEqual(comp['slip_probability'], 0.2)
        self.assertAlmostEqual(comp['overall']['baseline']['mean_reward'], 10.75)
        self.assertAlmostEqual(comp['overall']['improved']['mean_reward'], 11.35)
        self.assertAlmostEqual(comp['overall']['delta']['mean_reward'], 0.6)
        self.assertAlmostEqual(comp['overall']['delta']['mean_steps'], -1.0)
        self.assertIn('warehouse_a', comp['per_map'])
        self.assertIn('warehouse_b', comp['per_map'])

        table = format_markdown_table(comp)
        self.assertIn('Baseline (A*)', table)
        self.assertIn('Improved (VI)', table)
        self.assertIn('Overall', table)

    def test_export_comparison_csv_and_chart(self):
        baseline = {
            'maps': ['warehouse_a'],
            'slip_probability': 0.2,
            'results': [{'map': 'warehouse_a', 'seed': 0, 'success': True, 'steps': 18, 'total_reward': 11.1}],
        }
        improved = {
            'maps': ['warehouse_a'],
            'slip_probability': 0.2,
            'results': [{'map': 'warehouse_a', 'seed': 0, 'success': True, 'steps': 16, 'total_reward': 11.6}],
        }
        comp = compare_reports(baseline, improved)

        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / 'comparison.csv'
            chart_path = Path(tmpdir) / 'comparison.png'

            export_comparison_csv(comp, csv_path)
            export_comparison_chart(comp, chart_path)

            self.assertTrue(csv_path.is_file())
            self.assertTrue(chart_path.is_file())
            self.assertGreater(chart_path.stat().st_size, 1000)

            with csv_path.open('r', encoding='utf-8') as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[-1]['scope'], 'overall')
            self.assertEqual(rows[-1]['agent'], 'Improved (VI)')


if __name__ == '__main__':
    unittest.main()
