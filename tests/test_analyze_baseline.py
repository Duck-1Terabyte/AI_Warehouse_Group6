
import csv
import tempfile
import unittest

from pathlib import Path

from experiments.analyze_baseline import (
    calculate_average,
    analyze_episodes,
    check_report_summary,
    export_summary_csv,
)


class AnalyzeBaselineTests(unittest.TestCase):

    # ==========================================
    # 1. TEST CALCULATE AVERAGE
    # ==========================================

    def test_calculate_average(self):
        self.assertEqual(
            calculate_average([2, 4, 6, 8]),
            5
        )

    def test_calculate_average_empty(self):
        self.assertIsNone(
            calculate_average([])
        )

    # ==========================================
    # 2. TEST ANALYZE EPISODES
    # ==========================================

    def test_analyze_episodes(self):

        episodes = [
            {
                "success": True,
                "total_reward": 10,
                "steps": 5
            },
            {
                "success": False,
                "total_reward": -2,
                "steps": 8
            },
            {
                "success": True,
                "total_reward": 14,
                "steps": 7
            }
        ]

        stats = analyze_episodes(episodes)

        self.assertEqual(stats["episodes"], 3)
        self.assertEqual(stats["successes"], 2)
        self.assertEqual(stats["failures"], 1)

        self.assertAlmostEqual(
            stats["success_rate"],
            2 / 3
        )

        self.assertAlmostEqual(
            stats["mean_reward"],
            22 / 3
        )

        self.assertAlmostEqual(
            stats["mean_steps"],
            20 / 3
        )

        self.assertEqual(
            stats["mean_steps_successful"],
            6
        )

        self.assertEqual(stats["min_reward"], -2)
        self.assertEqual(stats["max_reward"], 14)

        self.assertEqual(stats["min_steps"], 5)
        self.assertEqual(stats["max_steps"], 8)

    # ==========================================
    # 3. TEST EMPTY EPISODES
    # ==========================================

    def test_analyze_empty_episodes(self):

        stats = analyze_episodes([])

        self.assertEqual(stats["episodes"], 0)
        self.assertEqual(stats["successes"], 0)
        self.assertEqual(stats["failures"], 0)
        self.assertEqual(stats["success_rate"], 0)

        self.assertIsNone(stats["mean_reward"])
        self.assertIsNone(stats["mean_steps"])
        self.assertIsNone(stats["mean_steps_successful"])

        self.assertIsNone(stats["min_reward"])
        self.assertIsNone(stats["max_reward"])
        self.assertIsNone(stats["min_steps"])
        self.assertIsNone(stats["max_steps"])

    # ==========================================
    # 4. TEST ALL EPISODES FAILED
    # ==========================================

    def test_all_episodes_failed(self):

        episodes = [
            {
                "success": False,
                "total_reward": -5,
                "steps": 10
            },
            {
                "success": False,
                "total_reward": -3,
                "steps": 8
            }
        ]

        stats = analyze_episodes(episodes)

        self.assertEqual(stats["successes"], 0)
        self.assertEqual(stats["failures"], 2)
        self.assertEqual(stats["success_rate"], 0)

        self.assertIsNone(
            stats["mean_steps_successful"]
        )

        self.assertEqual(stats["mean_reward"], -4)

    # ==========================================
    # 5. TEST EXPORT CSV
    # ==========================================

    def test_export_summary_csv(self):

        report = {
            "maps": [
                "warehouse_a",
                "warehouse_b"
            ],

            "results": [
                {
                    "map": "warehouse_a",
                    "success": True,
                    "total_reward": 10,
                    "steps": 5
                },
                {
                    "map": "warehouse_a",
                    "success": False,
                    "total_reward": -2,
                    "steps": 8
                },
                {
                    "map": "warehouse_b",
                    "success": True,
                    "total_reward": 14,
                    "steps": 7
                }
            ]
        }

        with tempfile.TemporaryDirectory() as temp_dir:

            output_path = (
                Path(temp_dir) / "summary.csv"
            )

            export_summary_csv(
                report,
                output_path
            )

            # Kiểm tra file đã được tạo
            self.assertTrue(output_path.exists())

            # Đọc lại dữ liệu CSV
            with open(
                output_path,
                "r",
                newline="",
                encoding="utf-8-sig"
            ) as file:

                reader = csv.DictReader(file)
                rows = list(reader)

            # Overall + 2 warehouse = 3 dòng
            self.assertEqual(len(rows), 3)

            overall = rows[0]
            warehouse_a = rows[1]
            warehouse_b = rows[2]

            # Kiểm tra tổng thể
            self.assertEqual(overall["map"], "Overall")
            self.assertEqual(overall["episodes"], "3")
            self.assertEqual(overall["successes"], "2")
            self.assertEqual(overall["failures"], "1")

            self.assertAlmostEqual(
                float(overall["success_rate"]),
                2 / 3
            )

            # Kiểm tra Warehouse A
            self.assertEqual(
                warehouse_a["map"],
                "warehouse_a"
            )

            self.assertEqual(
                warehouse_a["episodes"],
                "2"
            )

            self.assertEqual(
                warehouse_a["successes"],
                "1"
            )

            # Kiểm tra Warehouse B
            self.assertEqual(
                warehouse_b["map"],
                "warehouse_b"
            )

            self.assertEqual(
                warehouse_b["episodes"],
                "1"
            )

            self.assertEqual(
                warehouse_b["successes"],
                "1"
            )

    # ==========================================
    # 6. TEST CHECK REPORT SUMMARY
    # ==========================================

    def test_check_report_summary_matches(self):

        episodes = [
            {"success": True, "total_reward": 10.1234, "steps": 5},
            {"success": False, "total_reward": -2.0, "steps": 8},
            {"success": True, "total_reward": 14.0, "steps": 7},
        ]

        stats = analyze_episodes(episodes)

        report = {
            "episodes": 3,
            "success_rate": 2 / 3,
            "mean_reward": round(stats["mean_reward"], 3),
            "mean_steps": round(stats["mean_steps"], 2),
            "mean_steps_successful": round(stats["mean_steps_successful"], 2),
        }

        self.assertTrue(check_report_summary(report, stats))

    def test_check_report_summary_mismatch(self):

        episodes = [
            {"success": True, "total_reward": 10.0, "steps": 5},
            {"success": True, "total_reward": 12.0, "steps": 7},
        ]

        stats = analyze_episodes(episodes)

        report = {
            "episodes": 2,
            "success_rate": 1.0,
            "mean_reward": 9.999,  # Sai lệch cố ý
            "mean_steps": 6.0,
            "mean_steps_successful": 6.0,
        }

        self.assertFalse(check_report_summary(report, stats))

    def test_check_report_summary_missing_field(self):

        episodes = [
            {"success": True, "total_reward": 10.0, "steps": 5},
        ]

        stats = analyze_episodes(episodes)

        report = {
            "episodes": 1,
            "success_rate": 1.0,
            "mean_reward": 10.0,
            "mean_steps": 5.0,
            # Thiếu trường mean_steps_successful
        }

        self.assertFalse(check_report_summary(report, stats))

    def test_check_report_summary_both_none_mean_steps_successful(self):

        episodes = [
            {"success": False, "total_reward": -5.0, "steps": 10},
            {"success": False, "total_reward": -3.0, "steps": 8},
        ]

        stats = analyze_episodes(episodes)

        report = {
            "episodes": 2,
            "success_rate": 0.0,
            "mean_reward": -4.0,
            "mean_steps": 9.0,
            "mean_steps_successful": None,
        }

        self.assertTrue(check_report_summary(report, stats))

    def test_check_report_summary_one_none_or_invalid_value(self):

        episodes = [
            {"success": False, "total_reward": -5.0, "steps": 10},
        ]

        stats = analyze_episodes(episodes)

        report_one_none = {
            "episodes": 1,
            "success_rate": 0.0,
            "mean_reward": -5.0,
            "mean_steps": 10.0,
            "mean_steps_successful": 10.0,
        }

        self.assertFalse(check_report_summary(report_one_none, stats))

        report_invalid = {
            "episodes": 1,
            "success_rate": 0.0,
            "mean_reward": "not-a-number",
            "mean_steps": 10.0,
            "mean_steps_successful": None,
        }

        self.assertFalse(check_report_summary(report_invalid, stats))

    def test_check_report_summary_missing_key_in_stats(self):

        report = {
            "episodes": 2,
            "success_rate": 0.0,
            "mean_reward": -4.0,
            "mean_steps": 9.0,
            "mean_steps_successful": None,
        }

        stats_missing = {
            "episodes": 2,
            "success_rate": 0.0,
            "mean_reward": -4.0,
            "mean_steps": 9.0,
            # Thiếu key mean_steps_successful trong stats (không được đánh đồng với None)
        }

        self.assertFalse(check_report_summary(report, stats_missing))

    def test_check_report_summary_bool_values(self):

        stats = {
            "episodes": 1,
            "success_rate": 1.0,
            "mean_reward": 1.0,
            "mean_steps": 1.0,
            "mean_steps_successful": 1.0,
        }

        report_with_bool = {
            "episodes": True,
            "success_rate": 1.0,
            "mean_reward": 1.0,
            "mean_steps": 1.0,
            "mean_steps_successful": 1.0,
        }

        self.assertFalse(check_report_summary(report_with_bool, stats))

        stats_with_bool = dict(stats, success_rate=True)
        report_valid = dict(stats)
        self.assertFalse(check_report_summary(report_valid, stats_with_bool))

    def test_check_report_summary_nan_and_infinity(self):

        base = {
            "episodes": 1,
            "success_rate": 1.0,
            "mean_reward": 10.0,
            "mean_steps": 5.0,
            "mean_steps_successful": 5.0,
        }

        self.assertFalse(
            check_report_summary(dict(base, mean_reward=float("nan")), base)
        )
        self.assertFalse(
            check_report_summary(dict(base, mean_reward=float("inf")), base)
        )
        self.assertFalse(
            check_report_summary(dict(base, mean_steps=float("-inf")), base)
        )

    def test_check_report_summary_non_dict_inputs(self):

        valid = {
            "episodes": 1,
            "success_rate": 1.0,
            "mean_reward": 10.0,
            "mean_steps": 5.0,
            "mean_steps_successful": 5.0,
        }

        self.assertFalse(check_report_summary(None, valid))
        self.assertFalse(check_report_summary(["not", "a", "dict"], valid))
        self.assertFalse(check_report_summary(valid, None))
        self.assertFalse(check_report_summary(valid, "not-a-dict"))

    def test_check_report_summary_both_none_disallowed_fields(self):

        base = {
            "episodes": 2,
            "success_rate": 0.0,
            "mean_reward": -4.0,
            "mean_steps": 9.0,
            "mean_steps_successful": None,
        }

        # Cả report và stats cùng None ở mean_reward -> FAIL
        both_none_reward = dict(base, mean_reward=None)
        self.assertFalse(
            check_report_summary(both_none_reward, both_none_reward)
        )

        # Cả report và stats cùng None ở episodes -> FAIL
        both_none_episodes = dict(base, episodes=None)
        self.assertFalse(
            check_report_summary(both_none_episodes, both_none_episodes)
        )

        # Cả report và stats cùng None ở mean_steps_successful -> PASS
        self.assertTrue(check_report_summary(base, base))


if __name__ == "__main__":
    unittest.main()
