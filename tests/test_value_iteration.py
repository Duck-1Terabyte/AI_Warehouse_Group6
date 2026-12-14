import unittest

from value_iteration import (
    ACTIONS,
    expected_action_value,
    extract_policy,
    solve,
    value_iteration,
)


def build_linear_goal_mdp():
    """3-state corridor: (0,0,True) -> (0,1,True) -> (0,2,True) [Goal]."""
    states = [(0, 0, True), (0, 1, True), (0, 2, True)]
    transitions = {}
    goal = (0, 2, True)

    for c in (0, 1):
        state = (0, c, True)
        for action in ACTIONS:
            if action == 'RIGHT':
                nc = c + 1
                next_state = (0, nc, True)
                terminal = next_state == goal
                reward = 10.0 if terminal else -0.1
                transitions[(state, action)] = [(1.0, next_state, reward, terminal)]
            elif action == 'LEFT' and c > 0:
                transitions[(state, action)] = [(1.0, (0, c - 1, True), -0.1, False)]
            else:
                # Hit corridor wall/boundary: stay in place with collision penalty.
                transitions[(state, action)] = [(1.0, state, -0.6, False)]

    for action in ACTIONS:
        transitions[(goal, action)] = [(1.0, goal, 0.0, True)]

    return states, transitions


def build_two_stage_corridor_mdp():
    """6-state corridor: Pickup at (0,0), Start at (0,1), Goal at (0,2)."""
    states = [(0, c, carrying) for c in (0, 1, 2) for carrying in (False, True)]
    transitions = {}
    pickup_col = 0
    goal_col = 2

    for c in (0, 1, 2):
        for carrying in (False, True):
            state = (0, c, carrying)
            if carrying and c == goal_col:
                for action in ACTIONS:
                    transitions[(state, action)] = [(1.0, state, 0.0, True)]
                continue

            for action in ACTIONS:
                if action == 'LEFT' and c > 0:
                    nc = c - 1
                    hit_wall = False
                elif action == 'RIGHT' and c < 2:
                    nc = c + 1
                    hit_wall = False
                else:
                    nc = c
                    hit_wall = True

                next_carrying = carrying or (nc == pickup_col)
                terminal = next_carrying and (nc == goal_col)
                reward = -0.1
                if hit_wall:
                    reward -= 0.5
                if not carrying and next_carrying:
                    reward += 2.0
                if terminal:
                    reward += 10.0

                transitions[(state, action)] = [
                    (1.0, (0, nc, next_carrying), reward, terminal)
                ]

    return states, transitions


class ValueIterationTests(unittest.TestCase):
    def test_expected_action_value_deterministic_and_stochastic(self):
        values = {'A': 5.0, 'B': -2.0}
        det_outcomes = [(1.0, 'A', -0.1, False)]
        self.assertAlmostEqual(
            expected_action_value(det_outcomes, values, gamma=0.9),
            -0.1 + 0.9 * 5.0,
        )

        stoch_outcomes = [
            (0.8, 'A', -0.1, False),
            (0.1, 'B', -0.6, False),
            (0.1, 'A', -0.1, False),
        ]
        expected = 0.8 * (-0.1 + 0.9 * 5.0) + 0.1 * (-0.6 + 0.9 * -2.0) + 0.1 * (-0.1 + 0.9 * 5.0)
        self.assertAlmostEqual(
            expected_action_value(stoch_outcomes, values, gamma=0.9),
            expected,
        )

    def test_expected_action_value_ignores_future_value_at_terminal(self):
        goal = (0, 2, True)
        values = {goal: 999.0}
        terminal_move = [(1.0, goal, 10.0, True)]
        self.assertAlmostEqual(
            expected_action_value(terminal_move, values, gamma=0.99),
            10.0,
        )
        terminal_self_loop = [(1.0, goal, 0.0, True)]
        self.assertAlmostEqual(
            expected_action_value(terminal_self_loop, values, gamma=0.99),
            0.0,
        )

    def test_hand_calculated_linear_mdp_iterations_and_convergence(self):
        states, transitions = build_linear_goal_mdp()

        # Iteration 1: V_0 = 0 -> V_1[(0,1,True)] = 10.0, V_1[(0,0,True)] = -0.1, V_1[(0,2,True)] = 0.0
        v1, _, iters1 = value_iteration(states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=1)
        self.assertEqual(iters1, 1)
        self.assertAlmostEqual(v1[(0, 1, True)], 10.0)
        self.assertAlmostEqual(v1[(0, 0, True)], -0.1)
        self.assertAlmostEqual(v1[(0, 2, True)], 0.0)

        # Iteration 2: V_2[(0,0,True)] = -0.1 + 0.9 * 10.0 = 8.9
        v2, _, iters2 = value_iteration(states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=2)
        self.assertEqual(iters2, 2)
        self.assertAlmostEqual(v2[(0, 0, True)], 8.9)
        self.assertAlmostEqual(v2[(0, 1, True)], 10.0)
        self.assertAlmostEqual(v2[(0, 2, True)], 0.0)

        # Full convergence: delta = 0 on iteration 3
        v_final, policy, iters = value_iteration(states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=100)
        self.assertEqual(iters, 3)
        self.assertAlmostEqual(v_final[(0, 0, True)], 8.9)
        self.assertAlmostEqual(v_final[(0, 1, True)], 10.0)
        self.assertAlmostEqual(v_final[(0, 2, True)], 0.0)

        solved_policy = solve(states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=100)
        self.assertEqual(policy, solved_policy)
        self.assertEqual(solved_policy[(0, 0, True)], 'RIGHT')
        self.assertEqual(solved_policy[(0, 1, True)], 'RIGHT')
        for state in states:
            self.assertIn(solved_policy[state], ACTIONS)

    def test_stochastic_mdp_avoids_risky_slip(self):
        states = ['START', 'GOAL', 'TRAP']
        transitions = {}

        # RIGHT is high nominal reward (+4.0) but 50% slip into TRAP (-20.0) -> EV = 0.5*4 + 0.5*(-20) = -8.0
        transitions[('START', 'RIGHT')] = [
            (0.5, 'GOAL', 4.0, True),
            (0.5, 'TRAP', -20.0, True),
        ]
        # DOWN is safe (+2.0) with 100% probability -> EV = +2.0
        transitions[('START', 'DOWN')] = [(1.0, 'GOAL', 2.0, True)]
        transitions[('START', 'UP')] = [(1.0, 'START', -0.6, False)]
        transitions[('START', 'LEFT')] = [(1.0, 'START', -0.6, False)]

        for terminal_state in ('GOAL', 'TRAP'):
            for action in ACTIONS:
                transitions[(terminal_state, action)] = [(1.0, terminal_state, 0.0, True)]

        policy = solve(states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=100)
        self.assertEqual(policy['START'], 'DOWN')

    def test_two_stage_pickup_and_delivery_mdp(self):
        states, transitions = build_two_stage_corridor_mdp()
        policy = solve(states, transitions, gamma=0.99, epsilon=1e-6, max_iterations=1000)

        # Before pickup: move LEFT toward (0,0)
        self.assertEqual(policy[(0, 1, False)], 'LEFT')
        self.assertEqual(policy[(0, 2, False)], 'LEFT')
        # After pickup: move RIGHT toward Goal (0,2)
        self.assertEqual(policy[(0, 0, True)], 'RIGHT')
        self.assertEqual(policy[(0, 1, True)], 'RIGHT')
        for state in states:
            self.assertIn(policy[state], ACTIONS)

    def test_gamma_discount_tradeoff(self):
        states = ['S0', 'S1', 'DONE']
        transitions = {
            ('S0', 'UP'): [(1.0, 'DONE', 2.0, True)],     # Immediate +2.0
            ('S0', 'RIGHT'): [(1.0, 'S1', 0.0, False)],   # Delayed +10.0 in 2 steps
            ('S1', 'RIGHT'): [(1.0, 'DONE', 10.0, True)],
        }
        for action in ACTIONS:
            transitions[('DONE', action)] = [(1.0, 'DONE', 0.0, True)]

        myopic_policy = solve(states, transitions, gamma=0.1, epsilon=1e-6, max_iterations=100)
        farsighted_policy = solve(states, transitions, gamma=0.9, epsilon=1e-6, max_iterations=100)
        self.assertEqual(myopic_policy['S0'], 'UP')
        self.assertEqual(farsighted_policy['S0'], 'RIGHT')

    def test_max_iterations_limit_and_invalid_params(self):
        # Non-terminating loop with constant +1 reward never converges for gamma=1.0
        states = ['LOOP']
        transitions = {('LOOP', 'UP'): [(1.0, 'LOOP', 1.0, False)]}
        values, policy, iters = value_iteration(states, transitions, gamma=1.0, epsilon=1e-6, max_iterations=5)
        self.assertEqual(iters, 5)
        self.assertAlmostEqual(values['LOOP'], 5.0)
        self.assertEqual(policy['LOOP'], 'UP')

        # Empty states
        self.assertEqual(solve([], {}), {})
        self.assertEqual(extract_policy([], {}, {}), {})

        # Invalid parameters
        with self.assertRaises(ValueError):
            solve(states, transitions, gamma=1.1)
        with self.assertRaises(ValueError):
            solve(states, transitions, gamma=-0.1)
        with self.assertRaises(ValueError):
            solve(states, transitions, epsilon=-1e-3)
        with self.assertRaises(ValueError):
            solve(states, transitions, max_iterations=-1)


if __name__ == '__main__':
    unittest.main()
