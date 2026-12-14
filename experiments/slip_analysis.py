"""Slip sensitivity evaluation script (TV2 - Day 2/3).

Runs both locked snapshots (baseline and improved) at slip=0.4 across
the standard 3 maps x 10 seeds = 30 episodes per agent.
"""
import argparse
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


def main():
    parser = argparse.ArgumentParser(description='Evaluate baseline and improved snapshots under slip=0.4')
    parser.add_argument('--baseline', default='experiments/baseline_agent.py')
    parser.add_argument('--improved', default='experiments/improved_agent.py')
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--slip', type=float, default=0.40)
    parser.add_argument('--maps', nargs='+', choices=tuple(MAPS), default=list(MAPS))
    parser.add_argument('--output-dir', default='results')
    args = parser.parse_args()

    if not 0.0 <= args.slip <= 1.0 or args.seeds < 1:
        parser.error('Require 0 <= slip <= 1 and seeds >= 1')

    snapshots = [
        ('baseline', Path(args.baseline), Path(args.output_dir) / 'slip_baseline_04.json'),
        ('improved', Path(args.improved), Path(args.output_dir) / 'slip_improved_04.json'),
    ]

    for label, agent_path, _ in snapshots:
        if not agent_path.is_file():
            raise FileNotFoundError(
                f'Snapshot "{label}" not found at {agent_path}. '
                'Wait until both baseline and improved snapshots are locked before running.'
            )

    for label, agent_path, out_path in snapshots:
        res = evaluate_snapshot(agent_path, args.maps, args.seeds, args.slip, out_path)
        print(
            f"[{label}] slip={args.slip} | episodes={res['episodes']} | "
            f"success={res['success_rate'] * 100:.1f}% | "
            f"mean_reward={res['mean_reward']:.3f} | "
            f"mean_steps={res['mean_steps']:.2f} | "
            f"mean_steps_successful={res['mean_steps_successful']} -> {out_path}"
        )


if __name__ == '__main__':
    main()
