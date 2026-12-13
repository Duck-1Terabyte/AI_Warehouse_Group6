import unittest
from core.environment import ACTIONS, Config, MAPS, Warehouse
import mdp


def _normalize_outcomes(outcomes):
    """Round probabilities and rewards slightly for stable floating-point comparison."""
    return sorted(
        (round(prob, 9), ns, round(reward, 9), term)
        for prob, ns, reward, term in outcomes
    )


class MDPTests(unittest.TestCase):
    def test_states_and_terminal(self):
        env = Warehouse('warehouse_a')
        obs = env.observation()
        self.assertEqual(mdp.states(obs), env.all_states())

        goal_r, goal_c = env.goal
        self.assertFalse(mdp.is_terminal(obs, (goal_r, goal_c, False)))
        self.assertTrue(mdp.is_terminal(obs, (goal_r, goal_c, True)))
        self.assertEqual(
            mdp.transition_outcomes(obs, (goal_r, goal_c, True), 'UP'),
            [(1.0, (goal_r, goal_c, True), 0.0, True)],
        )

    def test_probabilities_sum_to_one(self):
        for map_name in MAPS:
            for slip in (0.0, 0.2, 1.0):
                env = Warehouse(map_name, config=Config(slip_probability=slip))
                obs = env.observation()
                for state in mdp.states(obs):
                    for action in ACTIONS:
                        outcomes = mdp.transition_outcomes(obs, state, action)
                        total_prob = sum(prob for prob, _, _, _ in outcomes)
                        self.assertAlmostEqual(total_prob, 1.0, places=9)

    def test_matches_warehouse_engine_across_slips(self):
        for map_name in MAPS:
            for slip in (0.0, 0.2, 1.0):
                env = Warehouse(map_name, config=Config(slip_probability=slip))
                obs = env.observation()
                for state in env.all_states():
                    for action in ACTIONS:
                        expected = _normalize_outcomes(env.transition_outcomes(state, action))
                        actual = _normalize_outcomes(mdp.transition_outcomes(obs, state, action))
                        self.assertEqual(
                            actual,
                            expected,
                            msg=f'Mismatch on {map_name}, slip={slip}, state={state}, action={action}',
                        )


if __name__ == '__main__':
    unittest.main()
