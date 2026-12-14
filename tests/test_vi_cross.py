import unittest

from core.environment import ACTIONS, Config, MAPS, Warehouse
import mdp
from value_iteration import expected_action_value, solve, value_iteration


class ValueIterationCrossTests(unittest.TestCase):
    def _build_transitions(self, obs):
        all_states = mdp.states(obs)
        transitions = {}
        for state in all_states:
            for action in ACTIONS:
                transitions[(state, action)] = mdp.transition_outcomes(obs, state, action)
        return all_states, transitions

    def test_hand_calculated_bellman_update_with_mdp(self):
        # 1x3 grid: S at (0,0), P at (0,1), G at (0,2), deterministic (slip=0.0)
        env = Warehouse(grid=['SPG'], config=Config(slip_probability=0.0))
        obs = env.observation()
        all_states, transitions = self._build_transitions(obs)

        # State (0, 1, True) moving RIGHT reaches terminal (0, 2, True):
        # reward = step(-0.1) + delivery(+10.0) + shaping(+0.15 * (1 - 0)) = 10.05
        v1, _, iters1 = value_iteration(all_states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=1)
        self.assertEqual(iters1, 1)
        self.assertAlmostEqual(v1[(0, 2, True)], 0.0, places=9)
        self.assertAlmostEqual(v1[(0, 1, True)], 10.05, places=9)

        # State (0, 0, False) moving RIGHT picks up at (0, 1) -> (0, 1, True):
        # reward = step(-0.1) + pickup(+2.0) = 1.9 (no shaping on stage change)
        # Iteration 2 uses V_1[(0, 1, True)] = 10.05 -> 1.9 + 0.9 * 10.05 = 10.945
        v2, _, iters2 = value_iteration(all_states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=2)
        self.assertEqual(iters2, 2)
        self.assertAlmostEqual(v2[(0, 0, False)], 10.945, places=9)

    def test_terminal_state_value_and_policy(self):
        env = Warehouse('warehouse_a', config=Config(slip_probability=0.2))
        obs = env.observation()
        all_states, transitions = self._build_transitions(obs)

        values, policy, _ = value_iteration(all_states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=500)
        goal_state = (env.goal[0], env.goal[1], True)

        self.assertAlmostEqual(values[goal_state], 0.0, places=9)
        self.assertIn(policy[goal_state], ACTIONS)

        # Terminal outcome must not add gamma * V(goal_state)
        self.assertAlmostEqual(
            expected_action_value([(1.0, goal_state, 10.0, True)], {goal_state: 123.0}, gamma=0.99),
            10.0,
            places=9,
        )

    def test_max_iterations_and_epsilon_limit(self):
        env = Warehouse('warehouse_a', config=Config(slip_probability=0.2))
        obs = env.observation()
        all_states, transitions = self._build_transitions(obs)

        v0, p0, iters0 = value_iteration(all_states, transitions, max_iterations=0)
        self.assertEqual(iters0, 0)
        self.assertTrue(all(v == 0.0 for v in v0.values()))
        self.assertEqual(set(p0.keys()), set(all_states))

        _, _, iters5 = value_iteration(all_states, transitions, epsilon=1e-12, max_iterations=5)
        self.assertEqual(iters5, 5)

    def test_mdp_and_solver_end_to_end_on_all_maps(self):
        for map_name in MAPS:
            env = Warehouse(map_name, seed=0, config=Config(slip_probability=0.0))
            obs = env.observation()
            all_states, transitions = self._build_transitions(obs)
            policy = solve(all_states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=1000)

            self.assertEqual(set(policy.keys()), set(all_states))
            for action in policy.values():
                self.assertIn(action, ACTIONS)

            # Follow greedy policy deterministically to verify task completion
            while not env.done:
                state = (obs['position'][0], obs['position'][1], obs['carrying'])
                obs, _, _, info = env.step(policy[state])
            self.assertTrue(info['success'], msg=f'Policy failed to solve {map_name} deterministically')


if __name__ == '__main__':
    unittest.main()
