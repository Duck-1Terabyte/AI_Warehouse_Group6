
import unittest

from core.environment import Config, MAPS, Warehouse
from astar import astar
import mdp


class AStarMDPIntegrationTests(unittest.TestCase):

    def follow_path(self, obs, state, path):
        """Mô phỏng đường đi A* bằng mô hình MDP."""

        for action in path:
            outcomes = mdp.transition_outcomes(
                obs,
                state,
                action
            )

            # Khi slip = 0, chỉ có một kết quả có thể xảy ra
            self.assertEqual(len(outcomes), 1)

            probability, next_state, reward, terminal = outcomes[0]

            self.assertAlmostEqual(probability, 1.0)

            # Tính vị trí dự kiến theo hành động A*
            dr, dc = mdp.DELTAS[action]

            expected_position = (
                state[0] + dr,
                state[1] + dc
            )

            # MDP phải đưa robot đến đúng ô A* dự kiến
            self.assertEqual(
                next_state[:2],
                expected_position
            )

            # A* không được chọn hành động đâm vào tường
            self.assertNotEqual(
                next_state[:2],
                state[:2]
            )

            state = next_state

        return state

    def test_astar_paths_match_mdp_without_slip(self):

        for map_name in MAPS:

            with self.subTest(map_name=map_name):

                env = Warehouse(
                    map_name,
                    seed=0,
                    config=Config(slip_probability=0.0)
                )

                obs = env.observation()

                # Trạng thái ban đầu: chưa lấy hàng
                state = (
                    env.start[0],
                    env.start[1],
                    False
                )

                # Giai đoạn 1: Đi đến điểm lấy hàng
                pickup_path = astar(
                    obs["grid"],
                    env.start,
                    env.pickup
                )

                self.assertIsNotNone(pickup_path)

                state = self.follow_path(
                    obs,
                    state,
                    pickup_path
                )

                # Phải đến điểm lấy hàng
                self.assertEqual(state[:2], env.pickup)

                # MDP phải cập nhật trạng thái mang hàng
                self.assertTrue(state[2])

                # Giai đoạn 2: Đi đến điểm giao hàng
                goal_path = astar(
                    obs["grid"],
                    state[:2],
                    env.goal
                )

                self.assertIsNotNone(goal_path)

                state = self.follow_path(
                    obs,
                    state,
                    goal_path
                )

                # Phải đến đúng điểm giao hàng
                self.assertEqual(state[:2], env.goal)

                # MDP phải xác nhận episode hoàn thành
                self.assertTrue(
                    mdp.is_terminal(obs, state)
                )


if __name__ == "__main__":
    unittest.main()
