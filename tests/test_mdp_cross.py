
import unittest

from core.environment import Config, MAPS, Warehouse
import mdp


def normalize_outcomes(outcomes):
    """Chuẩn hóa kết quả để so sánh số thực."""
    return sorted(
        (
            round(prob, 9),
            next_state,
            round(reward, 9),
            terminal,
        )
        for prob, next_state, reward, terminal in outcomes
    )


class MDPCrossTests(unittest.TestCase):

    def find_wall_case(self, obs):
        """Tìm một vị trí có thể di chuyển trực tiếp vào tường."""
        grid = obs["grid"]
        height = len(grid)
        width = len(grid[0])
        pickup = tuple(obs["pickup"])

        for r in range(height):
            for c in range(width):
                if grid[r][c] == "#" or (r, c) == pickup:
                    continue

                for action, (dr, dc) in mdp.DELTAS.items():
                    nr, nc = r + dr, c + dc

                    if (
                        not (0 <= nr < height and 0 <= nc < width)
                        or grid[nr][nc] == "#"
                    ):
                        return (r, c, False), action

        self.fail("Không tìm thấy vị trí kiểm tra va chạm.")

    def find_pickup_case(self, obs):
        """Tìm vị trí có thể đi thẳng vào điểm lấy hàng."""
        grid = obs["grid"]
        pickup = tuple(obs["pickup"])

        for r, row in enumerate(grid):
            for c, cell in enumerate(row):
                if cell == "#" or (r, c) == pickup:
                    continue

                for action, (dr, dc) in mdp.DELTAS.items():
                    if (r + dr, c + dc) == pickup:
                        return (r, c, False), action

        self.fail("Không tìm thấy vị trí kiểm tra pickup.")

    def test_wall_collision_and_reward(self):
        """Kiểm tra va tường, vị trí robot và collision reward."""

        for map_name in MAPS:
            with self.subTest(map_name=map_name):

                env = Warehouse(
                    map_name,
                    seed=0,
                    config=Config(slip_probability=0.0),
                )

                obs = env.observation()
                state, action = self.find_wall_case(obs)

                actual = mdp.transition_outcomes(
                    obs, state, action
                )

                expected = env.transition_outcomes(
                    state, action
                )

                self.assertEqual(len(actual), 1)

                probability, next_state, reward, terminal = actual[0]

                # Robot phải đứng nguyên vị trí khi va tường.
                self.assertEqual(next_state, state)

                self.assertAlmostEqual(probability, 1.0)
                self.assertFalse(terminal)

                # Reward phải bao gồm phạt va chạm.
                expected_reward = (
                    obs["rewards"]["step"]
                    + obs["rewards"]["collision"]
                )

                self.assertAlmostEqual(reward, expected_reward)

                # Đối chiếu với engine gốc.
                self.assertEqual(
                    normalize_outcomes(actual),
                    normalize_outcomes(expected),
                )

    def test_pickup_and_reward(self):
        """Kiểm tra pickup, carrying và reward."""

        for map_name in MAPS:
            with self.subTest(map_name=map_name):

                env = Warehouse(
                    map_name,
                    seed=0,
                    config=Config(slip_probability=0.0),
                )

                obs = env.observation()
                state, action = self.find_pickup_case(obs)

                actual = mdp.transition_outcomes(
                    obs, state, action
                )

                expected = env.transition_outcomes(
                    state, action
                )

                self.assertEqual(len(actual), 1)

                probability, next_state, reward, terminal = actual[0]

                # Robot phải đến đúng điểm lấy hàng.
                self.assertEqual(
                    next_state[:2],
                    tuple(obs["pickup"]),
                )

                # Trạng thái mang hàng phải được cập nhật.
                self.assertTrue(next_state[2])

                self.assertAlmostEqual(probability, 1.0)

                # Kiểm tra reward nhận hàng.
                expected_reward = (
                    obs["rewards"]["step"]
                    + obs["rewards"]["pickup"]
                )

                if tuple(obs["pickup"]) == tuple(obs["goal"]):
                    expected_reward += obs["rewards"]["delivery"]

                self.assertAlmostEqual(reward, expected_reward)

                self.assertEqual(
                    terminal,
                    mdp.is_terminal(obs, next_state),
                )

                # Đối chiếu với engine gốc.
                self.assertEqual(
                    normalize_outcomes(actual),
                    normalize_outcomes(expected),
                )

    def test_stochastic_transitions_and_probabilities(self):
        """Kiểm tra xác suất trượt và reward với slip = 0.2."""

        for map_name in MAPS:
            with self.subTest(map_name=map_name):

                env = Warehouse(
                    map_name,
                    seed=0,
                    config=Config(slip_probability=0.2),
                )

                obs = env.observation()

                state = (
                    env.start[0],
                    env.start[1],
                    False,
                )

                for action in mdp.ACTIONS:

                    with self.subTest(action=action):

                        actual = mdp.transition_outcomes(
                            obs, state, action
                        )

                        expected = env.transition_outcomes(
                            state, action
                        )

                        # Xác suất của tất cả outcome phải bằng 1.
                        total_probability = sum(
                            prob for prob, _, _, _ in actual
                        )

                        self.assertAlmostEqual(
                            total_probability,
                            1.0,
                            places=9,
                        )

                        # Mỗi xác suất phải hợp lệ.
                        for probability, _, _, _ in actual:
                            self.assertGreater(probability, 0.0)

                        # Đối chiếu cả xác suất, trạng thái,
                        # reward và terminal với engine gốc.
                        self.assertEqual(
                            normalize_outcomes(actual),
                            normalize_outcomes(expected),
                        )


if __name__ == "__main__":
    unittest.main()
