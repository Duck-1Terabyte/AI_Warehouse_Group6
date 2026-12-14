
import json
import sys
from pathlib import Path
from math import isclose


# Đường dẫn mặc định đến file kết quả thực nghiệm
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REPORT = (
    PROJECT_ROOT / "results" / "baseline_02.json"
)


def load_report(file_path):
    """
    Đọc dữ liệu thực nghiệm từ file JSON.
    """

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def calculate_average(values):
    """
    Tính giá trị trung bình của một danh sách.
    """

    if not values:
        return None

    return sum(values) / len(values)


def analyze_episodes(episodes):
    """
    Phân tích danh sách các episode và trả về
    những chỉ số thống kê quan trọng.
    """

    total = len(episodes)

    successful = [
        episode
        for episode in episodes
        if episode["success"]
    ]

    rewards = [
        episode["total_reward"]
        for episode in episodes
    ]

    steps = [
        episode["steps"]
        for episode in episodes
    ]

    successful_steps = [
        episode["steps"]
        for episode in successful
    ]

    return {
        "episodes": total,
        "successes": len(successful),
        "failures": total - len(successful),

        "success_rate": (
            len(successful) / total
            if total > 0 else 0
        ),

        "mean_reward": calculate_average(rewards),

        "mean_steps": calculate_average(steps),

        "mean_steps_successful": calculate_average(
            successful_steps
        ),

        "min_reward": min(rewards) if rewards else None,

        "max_reward": max(rewards) if rewards else None,

        "min_steps": min(steps) if steps else None,

        "max_steps": max(steps) if steps else None,
    }


def print_summary(title, stats):
    """
    In các chỉ số thống kê ra Terminal.
    """

    print(f"\n{title}")
    print("-" * 55)

    print(f"Episodes:                 {stats['episodes']}")

    print(
        f"Successes:                "
        f"{stats['successes']}"
    )

    print(
        f"Failures:                 "
        f"{stats['failures']}"
    )

    print(
        f"Success rate:             "
        f"{stats['success_rate'] * 100:.2f}%"
    )

    print(
        f"Mean reward:              "
        f"{stats['mean_reward']:.3f}"
        if stats["mean_reward"] is not None
        else "Mean reward:              N/A"
    )

    print(
        f"Mean steps:               "
        f"{stats['mean_steps']:.3f}"
        if stats["mean_steps"] is not None
        else "Mean steps:               N/A"
    )

    print(
        f"Mean steps successful:    "
        f"{stats['mean_steps_successful']:.3f}"
        if stats["mean_steps_successful"] is not None
        else "Mean steps successful:    N/A"
    )

    print(f"Min reward:               {stats['min_reward']}")
    print(f"Max reward:               {stats['max_reward']}")

    print(f"Min steps:                {stats['min_steps']}")
    print(f"Max steps:                {stats['max_steps']}")


def check_report_summary(report, stats):
    """
    So sánh kết quả tự tính với số liệu tổng kết
    đã được lưu trong file JSON.

    Có xét đến độ chính xác khi làm tròn số.
    """

    comparisons = {
        "episodes": stats["episodes"],
        "success_rate": stats["success_rate"],
        "mean_reward": stats["mean_reward"],
        "mean_steps": stats["mean_steps"],
        "mean_steps_successful": stats["mean_steps_successful"],
    }

    # Số chữ số thập phân được lưu trong JSON
    rounding_digits = {
        "mean_reward": 3,
        "mean_steps": 2,
        "mean_steps_successful": 2,
    }

    print("\nKIEM TRA TINH NHAT QUAN")
    print("-" * 55)

    for key, calculated_value in comparisons.items():

        recorded_value = report.get(key)

        if recorded_value is None or calculated_value is None:
            print(f"{key}: KHONG DU DU LIEU")
            continue

        if key in rounding_digits:
            digits = rounding_digits[key]

            matched = (
                round(float(recorded_value), digits)
                == round(float(calculated_value), digits)
            )
        else:
            matched = isclose(
                float(recorded_value),
                float(calculated_value),
                rel_tol=1e-9,
                abs_tol=1e-9
            )

        status = "KHOP" if matched else "LECH"

        print(
            f"{key}: {status} "
            f"(JSON={recorded_value}, "
            f"Calculated={calculated_value:.6f})"
        )


def main():

    # Cho phép truyền đường dẫn JSON qua command line.
    # Nếu không truyền, sử dụng file mặc định.
    file_path = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else DEFAULT_REPORT
    )

    if not file_path.is_absolute():
        file_path = Path.cwd() / file_path

    if not file_path.exists():
        print(f"Khong tim thay file: {file_path}")
        return

    report = load_report(file_path)

    episodes = report["results"]

    if not episodes:
        print("Khong co du lieu episode.")
        return

    # Phân tích toàn bộ dữ liệu
    overall_stats = analyze_episodes(episodes)

    print("=" * 55)
    print("SMART WAREHOUSE - BASELINE A* ANALYSIS")
    print("=" * 55)

    print(f"File: {file_path}")
    print(f"Maps: {report['maps']}")
    print(f"Slip probability: {report['slip_probability']}")

    print_summary("OVERALL RESULTS", overall_stats)

    # Phân tích riêng từng bản đồ
    print("\n\nPER-MAP RESULTS")
    print("=" * 75)

    print(
        f"{'Map':<18}"
        f"{'Episodes':>10}"
        f"{'Success':>12}"
        f"{'Reward':>12}"
        f"{'Steps':>12}"
    )

    print("-" * 75)

    for map_name in report["maps"]:

        map_episodes = [
            episode
            for episode in episodes
            if episode["map"] == map_name
        ]

        stats = analyze_episodes(map_episodes)

        print(
            f"{map_name:<18}"
            f"{stats['episodes']:>10}"
            f"{stats['success_rate'] * 100:>11.1f}%"
            f"{stats['mean_reward']:>12.3f}"
            f"{stats['mean_steps']:>12.2f}"
        )

    # Tìm episode có reward thấp nhất và số bước cao nhất
    worst_reward = min(
        episodes,
        key=lambda episode: episode["total_reward"]
    )

    most_steps = max(
        episodes,
        key=lambda episode: episode["steps"]
    )

    print("\n\nNOTABLE EPISODES")
    print("-" * 55)

    print(
        f"Lowest reward: {worst_reward['map']}, "
        f"seed={worst_reward['seed']}, "
        f"reward={worst_reward['total_reward']}"
    )

    print(
        f"Most steps: {most_steps['map']}, "
        f"seed={most_steps['seed']}, "
        f"steps={most_steps['steps']}"
    )

    # Hiển thị các episode thất bại nếu có
    failures = [
        episode
        for episode in episodes
        if not episode["success"]
    ]

    print("\nFAILED EPISODES")

    if failures:
        for episode in failures:
            print(
                f"{episode['map']} - "
                f"seed={episode['seed']} - "
                f"steps={episode['steps']}"
            )
    else:
        print("Khong co episode that bai.")

    # Đối chiếu với summary trong JSON
    check_report_summary(report, overall_stats)

    print("\n" + "=" * 55)
    print("ANALYSIS COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()
