"""Cross-testing TV1's A* pathfinder and baseline replanning agent (TV3 - Day 2)."""
import unittest

import astar
from core.environment import ACTIONS, Config, Warehouse
from experiments.baseline_agent import Agent as BaselineAgent


class AStarCrossTests(unittest.TestCase):
    def test_manhattan_and_neighbors(self):
        self.assertEqual(astar.manhattan((0, 0), (3, 4)), 7)
        self.assertEqual(astar.manhattan((2, 5), (2, 5)), 0)

        grid = (
            'S.#',
            '...',
        )
        # Corner (0,0) has RIGHT -> (0,1) and DOWN -> (1,0); UP/LEFT out of bounds.
        nbrs_corner = astar.neighbors(grid, (0, 0))
        self.assertEqual(nbrs_corner, [('RIGHT', (0, 1)), ('DOWN', (1, 0))])

        # Cell (0,1) cannot move RIGHT into '#' at (0,2).
        nbrs_wall = astar.neighbors(grid, (0, 1))
        self.assertNotIn(('RIGHT', (0, 2)), nbrs_wall)
        self.assertEqual(nbrs_wall, [('DOWN', (1, 1)), ('LEFT', (0, 0))])

    def test_astar_shortest_path_and_edge_cases(self):
        grid = (
            'S.#..',
            '.##..',
            '....G',
        )
        path = astar.astar(grid, (0, 0), (2, 4))
        self.assertIsNotNone(path)
        self.assertEqual(len(path), 6)
        self.assertTrue(all(action in ACTIONS for action in path))

        # Same start and goal returns empty action list.
        self.assertEqual(astar.astar(grid, (0, 0), (0, 0)), [])

        # Unreachable target returns None.
        blocked_grid = (
            'S#.',
            '##.',
            '..G',
        )
        self.assertIsNone(astar.astar(blocked_grid, (0, 0), (2, 2)))

        # Starting or targeting on a wall returns None.
        self.assertIsNone(astar.astar(blocked_grid, (0, 1), (2, 2)))
        self.assertIsNone(astar.astar(blocked_grid, (0, 0), (1, 0)))

    def test_baseline_agent_replans_after_slip(self):
        grid = (
            'S....',
            '.....',
            '....P',
            '....G',
        )
        base_obs = {
            'grid': list(grid),
            'position': [0, 0],
            'carrying': False,
            'pickup': [2, 4],
            'goal': [3, 4],
            'actions': list(ACTIONS),
        }
        agent = BaselineAgent()
        agent.reset(base_obs)

        first_action = agent.act(base_obs)
        self.assertIn(first_action, ACTIONS)

        # Simulate an unexpected perpendicular slip to (1, 0) regardless of first_action.
        slipped_pos = [1, 0] if first_action != 'DOWN' else [0, 1]
        slipped_obs = dict(base_obs, position=slipped_pos)
        next_action = agent.act(slipped_obs)
        self.assertIn(next_action, ACTIONS)
        # Replanned path from slipped_pos must reach pickup (2, 4).
        self.assertEqual(
            len(agent.path),
            astar.manhattan(tuple(slipped_pos), (2, 4)),
        )

    def test_baseline_agent_switches_phase_and_completes_deterministic_map(self):
        env = Warehouse('warehouse_a', seed=0, config=Config(slip_probability=0.0))
        agent = BaselineAgent()
        obs = env.reset()
        agent.reset(obs)

        picked_up = False
        while not env.done:
            action = agent.act(obs)
            self.assertIn(action, ACTIONS)
            obs, _reward, _done, info = env.step(action)
            if obs['carrying']:
                picked_up = True

        self.assertTrue(picked_up)
        self.assertTrue(info['success'])
        self.assertLessEqual(info['steps'], 100)

    def test_baseline_agent_fallback_when_unreachable(self):
        unreachable_obs = {
            'grid': ['S#P', '###', '..G'],
            'position': [0, 0],
            'carrying': False,
            'pickup': [0, 2],
            'goal': [2, 2],
            'actions': list(ACTIONS),
        }
        agent = BaselineAgent()
        agent.reset(unreachable_obs)
        action = agent.act(unreachable_obs)
        self.assertIn(action, ACTIONS)


if __name__ == '__main__':
    unittest.main()
