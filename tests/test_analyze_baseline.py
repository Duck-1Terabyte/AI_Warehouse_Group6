
import csv
import tempfile
import unittest

from pathlib import Path

from experiments.analyze_baseline import (
    calculate_average,
    analyze_episodes,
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


if __name__ == "__main__":
    unittest.main()
