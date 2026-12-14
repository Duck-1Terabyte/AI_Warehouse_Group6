"""Integration tests for self-contained agent.py and improved snapshot (TV3 - Day 2)."""
from pathlib import Path
import unittest

from core.environment import ACTIONS, Config, MAPS, Warehouse
from core.runner import evaluate, load_agent, run_episode
import mdp
import value_iteration


ROOT = Path(__file__).resolve().parents[1]


class IntegrationTests(unittest.TestCase):
    def test_agent_policy_matches_mdp_and_value_iteration_modules(self):
        agent_cls = load_agent(ROOT / 'agent.py')
        env = Warehouse('warehouse_a', seed=0, config=Config(slip_probability=0.2))
        obs = env.reset()

        agent = agent_cls()
        agent.reset(obs)

        states = mdp.states(obs)
        transitions = {
            (state, action): mdp.transition_outcomes(obs, state, action)
            for state in states
            for action in ACTIONS
        }
        expected_policy = value_iteration.solve(states, transitions)

        self.assertEqual(agent.policy, expected_policy)

    def test_agent_succeeds_all_public_maps_deterministic_and_stochastic(self):
        agent_cls = load_agent(ROOT / 'agent.py')
        for map_name in MAPS:
            det_result = run_episode(agent_cls, map_name=map_name, seed=0, slip_probability=0.0)
            self.assertTrue(det_result['success'], f'Failed deterministic run on {map_name}')
            for step_info in det_result['trajectory'][1:]:
                self.assertIn(step_info['action'], ACTIONS)

            for seed in range(3):
                stoch_result = run_episode(agent_cls, map_name=map_name, seed=seed, slip_probability=0.2)
                self.assertTrue(
                    stoch_result['success'],
                    f'Failed stochastic run on {map_name} seed={seed}',
                )

    def test_agent_generalizes_to_unseen_custom_grid(self):
        custom_grid = [
            '..#..G',
            '.##.#.',
            'S...#.',
            '.#....',
            '...P..',
        ]
        agent_cls = load_agent(ROOT / 'agent.py')
        env = Warehouse(grid=custom_grid, seed=7, config=Config(slip_probability=0.2))
        agent = agent_cls()
        obs = env.reset()
        agent.reset(obs)

        while not env.done:
            action = agent.act(obs)
            self.assertIn(action, ACTIONS)
            obs, _reward, _done, info = env.step(action)

        self.assertTrue(info['success'])
        self.assertLessEqual(info['steps'], 100)

    def test_improved_snapshot_matches_agent_and_evaluate(self):
        agent_cls = load_agent(ROOT / 'agent.py')
        improved_cls = load_agent(ROOT / 'experiments' / 'improved_agent.py')

        rep_agent = evaluate(agent_cls, maps=['warehouse_a'], seeds=[0, 1], slip_probability=0.2)
        rep_improved = evaluate(improved_cls, maps=['warehouse_a'], seeds=[0, 1], slip_probability=0.2)

        self.assertEqual(rep_agent['success_rate'], 1.0)
        self.assertEqual(rep_agent, rep_improved)


if __name__ == '__main__':
    unittest.main()
