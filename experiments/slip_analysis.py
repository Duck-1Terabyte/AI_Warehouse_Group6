"""Slip sensitivity evaluation and comparison script (TV2 - Day 3).

Evaluates both locked snapshots (baseline and improved) at slip=0.4 across
3 maps x 10 seeds = 30 episodes each (60 episodes total), compares against
the locked slip=0.2 JSON results, and exports CSV + chart artifacts.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.environment import MAPS
from core.runner import evaluate, load_agent


def evaluate_snapshot(agent_path, maps, seeds, slip, output_path):
    """Load an agent snapshot, evaluate it, and save JSON results."""
    agent_cls = load_agent(agent_path)
    result = evaluate(
        agent_cls,
        maps=maps,
        seeds=range(seeds),
        slip_probability=slip,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding='utf8')
    return result


def load_json(path):
    """Load an evaluation JSON report from disk."""
    return json.loads(Path(path).read_text(encoding='utf8'))


def summarize_row(agent_label, slip, data):
    """Extract the 4 required metrics from an evaluation result dict."""
    return {
        'agent': agent_label,
        'slip': slip,
        'episodes': data['episodes'],
        'success_rate': data['success_rate'],
        'mean_reward': data['mean_reward'],
        'mean_steps': data['mean_steps'],
        'mean_steps_successful': data['mean_steps_successful'],
    }


def write_comparison_csv(rows, csv_path):
    """Save comparison table of slip=0.2 and slip=0.4 metrics to CSV."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        'agent',
        'slip',
        'episodes',
        'success_rate',
        'mean_reward',
        'mean_steps',
        'mean_steps_successful',
    ]
    with csv_path.open('w', newline='', encoding='utf8') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def render_svg_chart(rows, svg_path):
    """Render a standalone SVG bar chart comparing mean_reward and mean_steps."""
    width, height = 760, 360
    panels = [
        ('Mean Reward (higher is better)', 'mean_reward', 0.0, 14.0, 40),
        ('Mean Steps (lower is better)', 'mean_steps', 0.0, 40.0, 400),
    ]
    colors = {'baseline': '#d97706', 'improved': '#2563eb'}
    slips = [0.2, 0.4]
    lookup = {(r['agent'], float(r['slip'])): r for r in rows}

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" font-family="Segoe UI, Arial, sans-serif">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<text x="380" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        'Slip Sensitivity Comparison (slip = 0.2 vs 0.4, 3 maps x 10 seeds)</text>',
        '<rect x="275" y="42" width="12" height="12" fill="#d97706"/>',
        '<text x="292" y="52" font-size="12" fill="#374151">Baseline (A*)</text>',
        '<rect x="405" y="42" width="12" height="12" fill="#2563eb"/>',
        '<text x="422" y="52" font-size="12" fill="#374151">Improved (Value Iteration)</text>',
    ]

    plot_y0, plot_h, plot_w = 85, 210, 300
    for title, key, min_v, max_v, x0 in panels:
        lines.append(f'<text x="{x0 + plot_w / 2}" y="74" text-anchor="middle" font-size="13" font-weight="600" fill="#1f2937">{title}</text>')
        lines.append(f'<line x1="{x0}" y1="{plot_y0 + plot_h}" x2="{x0 + plot_w}" y2="{plot_y0 + plot_h}" stroke="#9ca3af" stroke-width="1"/>')
        lines.append(f'<line x1="{x0}" y1="{plot_y0}" x2="{x0}" y2="{plot_y0 + plot_h}" stroke="#9ca3af" stroke-width="1"/>')

        for idx_s, slip in enumerate(slips):
            group_x = x0 + 55 + idx_s * 140
            lines.append(f'<text x="{group_x + 35}" y="{plot_y0 + plot_h + 20}" text-anchor="middle" font-size="12" fill="#374151">slip = {slip}</text>')
            for idx_a, agent in enumerate(('baseline', 'improved')):
                val = lookup[(agent, slip)][key]
                ratio = max(0.0, min(1.0, (val - min_v) / (max_v - min_v)))
                bar_h = ratio * (plot_h - 20)
                bx = group_x + idx_a * 40
                by = plot_y0 + plot_h - bar_h
                lines.append(f'<rect x="{bx}" y="{by:.1f}" width="32" height="{bar_h:.1f}" fill="{colors[agent]}" rx="3"/>')
                lines.append(f'<text x="{bx + 16}" y="{by - 6:.1f}" text-anchor="middle" font-size="11" fill="#111827">{val:.2f}</text>')

    lines.append('</svg>')
    svg_path.parent.mkdir(parents=True, exist_ok=True)
    svg_path.write_text('\n'.join(lines), encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description='Run slip=0.4 evaluation and compare against slip=0.2')
    parser.add_argument('--baseline', default='experiments/baseline_agent.py')
    parser.add_argument('--improved', default='experiments/improved_agent.py')
    parser.add_argument('--baseline-02', default='results/baseline_02.json')
    parser.add_argument('--improved-02', default='results/improved_02.json')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--slip', type=float, default=0.40)
    parser.add_argument('--maps', nargs='+', choices=tuple(MAPS), default=list(MAPS))
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    if not 0.0 <= args.slip <= 1.0 or args.seeds < 1:
        parser.error('Require 0 <= slip <= 1 and seeds >= 1')

    out_dir = Path(args.output_dir)
    base_04 = evaluate_snapshot(args.baseline, args.maps, args.seeds, args.slip, out_dir / 'slip_baseline_04.json')
    imp_04 = evaluate_snapshot(args.improved, args.maps, args.seeds, args.slip, out_dir / 'slip_improved_04.json')

    base_02 = load_json(args.baseline_02)
    imp_02 = load_json(args.improved_02)

    rows = [
        summarize_row('baseline', 0.2, base_02),
        summarize_row('baseline', args.slip, base_04),
        summarize_row('improved', 0.2, imp_02),
        summarize_row('improved', args.slip, imp_04),
    ]

    csv_path = out_dir / 'slip_comparison.csv'
    svg_path = out_dir / 'slip_comparison.svg'
    write_comparison_csv(rows, csv_path)
    render_svg_chart(rows, svg_path)

    print('\n=== Slip Sensitivity Summary ===')
    for r in rows:
        print(
            f"{r['agent']:8s} | slip={r['slip']:.1f} | ep={r['episodes']} | "
            f"success={r['success_rate']*100:5.1f}% | mean_reward={r['mean_reward']:6.3f} | "
            f"mean_steps={r['mean_steps']:5.2f} | mean_steps_succ={r['mean_steps_successful']}"
        )
    print('Saved:', csv_path, 'and', svg_path)


if __name__ == '__main__':
    main()
