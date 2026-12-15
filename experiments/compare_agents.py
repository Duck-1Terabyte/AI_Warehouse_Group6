"""Compare Baseline (A*) and Improved (Value Iteration) JSON benchmark reports (TV3 - Day 3)."""
import argparse
import csv
import json
from pathlib import Path
import statistics

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def load_report(path):
    """Load an evaluate.py JSON report from disk."""
    report_path = Path(path)
    with report_path.open('r', encoding='utf-8') as f:
        return json.load(f)


def summarize_episodes(episodes):
    """Compute the four required benchmark metrics from a list of episode dicts."""
    episode_list = list(episodes)
    count = len(episode_list)
    if count == 0:
        return {
            'episodes': 0,
            'success_rate': 0.0,
            'mean_reward': 0.0,
            'mean_steps': 0.0,
            'mean_steps_successful': None,
        }

    success_count = sum(1 for ep in episode_list if ep.get('success'))
    successful_steps = [ep['steps'] for ep in episode_list if ep.get('success')]
    return {
        'episodes': count,
        'success_rate': round(success_count / count, 4),
        'mean_reward': round(statistics.mean(ep['total_reward'] for ep in episode_list), 3),
        'mean_steps': round(statistics.mean(ep['steps'] for ep in episode_list), 2),
        'mean_steps_successful': round(statistics.mean(successful_steps), 2) if successful_steps else None,
    }


def _compute_delta(baseline_stats, improved_stats):
    """Compute (improved - baseline) deltas across comparable metrics."""
    b_mss = baseline_stats['mean_steps_successful']
    i_mss = improved_stats['mean_steps_successful']
    delta_mss = round(i_mss - b_mss, 2) if (b_mss is not None and i_mss is not None) else None
    return {
        'success_rate': round(improved_stats['success_rate'] - baseline_stats['success_rate'], 4),
        'mean_reward': round(improved_stats['mean_reward'] - baseline_stats['mean_reward'], 3),
        'mean_steps': round(improved_stats['mean_steps'] - baseline_stats['mean_steps'], 2),
        'mean_steps_successful': delta_mss,
    }


def compare_reports(baseline_report, improved_report):
    """Compare baseline and improved reports overall and per map."""
    baseline_results = baseline_report.get('results', [])
    improved_results = improved_report.get('results', [])

    overall_baseline = summarize_episodes(baseline_results)
    overall_improved = summarize_episodes(improved_results)

    map_names = []
    for name in list(baseline_report.get('maps', [])) + list(improved_report.get('maps', [])):
        if name not in map_names:
            map_names.append(name)
    for ep in baseline_results + improved_results:
        name = ep.get('map')
        if name and name not in map_names:
            map_names.append(name)

    per_map = {}
    for map_name in map_names:
        b_eps = [ep for ep in baseline_results if ep.get('map') == map_name]
        i_eps = [ep for ep in improved_results if ep.get('map') == map_name]
        b_stats = summarize_episodes(b_eps)
        i_stats = summarize_episodes(i_eps)
        per_map[map_name] = {
            'baseline': b_stats,
            'improved': i_stats,
            'delta': _compute_delta(b_stats, i_stats),
        }

    return {
        'slip_probability': baseline_report.get('slip_probability', improved_report.get('slip_probability')),
        'overall': {
            'baseline': overall_baseline,
            'improved': overall_improved,
            'delta': _compute_delta(overall_baseline, overall_improved),
        },
        'per_map': per_map,
    }


def format_markdown_table(comparison):
    """Format overall and per-map comparison metrics as a Markdown table."""
    lines = [
        '| Scope | Agent | Episodes | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |',
        '|---|---|---:|---:|---:|---:|---:|',
    ]

    def add_row(scope, label, stats):
        mss = 'N/A' if stats['mean_steps_successful'] is None else f"{stats['mean_steps_successful']:.2f}"
        lines.append(
            f"| {scope} | {label} | {stats['episodes']} | {stats['success_rate'] * 100:.1f}% | "
            f"{stats['mean_reward']:.3f} | {stats['mean_steps']:.2f} | {mss} |"
        )

    for map_name, entry in comparison['per_map'].items():
        add_row(map_name, 'Baseline (A*)', entry['baseline'])
        add_row(map_name, 'Improved (VI)', entry['improved'])

    overall = comparison['overall']
    add_row('Overall', 'Baseline (A*)', overall['baseline'])
    add_row('Overall', 'Improved (VI)', overall['improved'])
    return '\n'.join(lines)


def export_comparison_csv(comparison, output_path):
    """Export per-map and overall comparison rows to CSV."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'scope',
        'agent',
        'episodes',
        'success_rate',
        'mean_reward',
        'mean_steps',
        'mean_steps_successful',
        'delta_reward_vs_baseline',
        'delta_steps_vs_baseline',
    ]

    with out.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        scopes = list(comparison['per_map'].items()) + [('overall', comparison['overall'])]
        for scope, entry in scopes:
            for agent_key, label in (('baseline', 'Baseline (A*)'), ('improved', 'Improved (VI)')):
                stats = entry[agent_key]
                writer.writerow({
                    'scope': scope,
                    'agent': label,
                    'episodes': stats['episodes'],
                    'success_rate': stats['success_rate'],
                    'mean_reward': stats['mean_reward'],
                    'mean_steps': stats['mean_steps'],
                    'mean_steps_successful': stats['mean_steps_successful'],
                    'delta_reward_vs_baseline': entry['delta']['mean_reward'] if agent_key == 'improved' else 0.0,
                    'delta_steps_vs_baseline': entry['delta']['mean_steps'] if agent_key == 'improved' else 0.0,
                })


def export_comparison_chart(comparison, output_path):
    """Export a 2-panel grouped bar chart comparing Mean Reward and Mean Steps."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    scopes = list(comparison['per_map'].keys()) + ['Overall']
    entries = [comparison['per_map'][m] for m in comparison['per_map']] + [comparison['overall']]

    b_rewards = [e['baseline']['mean_reward'] for e in entries]
    i_rewards = [e['improved']['mean_reward'] for e in entries]
    b_steps = [e['baseline']['mean_steps'] for e in entries]
    i_steps = [e['improved']['mean_steps'] for e in entries]

    x = list(range(len(scopes)))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=180)
    slip = comparison.get('slip_probability', 0.2)

    panels = [
        (axes[0], b_rewards, i_rewards, 'Mean Reward (Higher is Better)', 'Mean Reward', '.3f'),
        (axes[1], b_steps, i_steps, 'Mean Steps (Lower is Better)', 'Mean Steps', '.2f'),
    ]

    for ax, b_vals, i_vals, title, ylabel, fmt in panels:
        bars_b = ax.bar([xi - width / 2 for xi in x], b_vals, width, label='Baseline (A*)', color='#4C78A8')
        bars_i = ax.bar([xi + width / 2 for xi in x], i_vals, width, label='Improved (VI)', color='#2CA02C')
        ax.set_title(title, fontsize=11, fontweight='bold', pad=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_xticks(x)
        ax.set_xticklabels(scopes, fontsize=9.5)
        ax.grid(axis='y', linestyle='--', alpha=0.35)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        top_val = max(b_vals + i_vals) if (b_vals or i_vals) else 1.0
        min_val = min(0.0, min(b_vals + i_vals) if (b_vals or i_vals) else 0.0)
        ax.set_ylim(min_val, top_val * 1.18 if top_val > 0 else 1.0)

        for bar in list(bars_b) + list(bars_i):
            val = bar.get_height()
            ax.annotate(
                format(val, fmt),
                xy=(bar.get_x() + bar.get_width() / 2, val),
                xytext=(0, 3),
                textcoords='offset points',
                ha='center',
                va='bottom',
                fontsize=8,
            )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc='upper center', bbox_to_anchor=(0.5, 0.93), ncol=2, fontsize=9.5)
    fig.suptitle(f'Baseline (A*) vs Improved (Value Iteration) at slip={slip}', fontsize=12.5, fontweight='bold', y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.86])
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Compare baseline and improved agent JSON reports.')
    parser.add_argument('--baseline', default='results/baseline_02.json')
    parser.add_argument('--improved', default='results/improved_02.json')
    parser.add_argument('--csv-out', default='results/comparison_02.csv')
    parser.add_argument('--chart-out', default='results/comparison_02.png')
    args = parser.parse_args()

    baseline_report = load_report(args.baseline)
    improved_report = load_report(args.improved)
    comparison = compare_reports(baseline_report, improved_report)

    print(format_markdown_table(comparison))
    delta = comparison['overall']['delta']
    print(
        f"\nOverall delta (Improved - Baseline): "
        f"reward={delta['mean_reward']:+.3f}, steps={delta['mean_steps']:+.2f}, "
        f"success_rate={delta['success_rate'] * 100:+.1f}%"
    )

    export_comparison_csv(comparison, args.csv_out)
    export_comparison_chart(comparison, args.chart_out)
    print(f'Saved CSV: {args.csv_out}')
    print(f'Saved Chart: {args.chart_out}')


if __name__ == '__main__':
    main()
