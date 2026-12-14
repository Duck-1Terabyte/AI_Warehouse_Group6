
import unittest

from astar import manhattan, neighbors, astar


class AStarTests(unittest.TestCase):

    # Kiểm tra khoảng cách Manhattan
    def test_manhattan(self):
        self.assertEqual(
            manhattan((0, 0), (3, 4)),
            7
        )

    # Kiểm tra neighbors không đi ra ngoài bản đồ
    # và không đi xuyên tường
    def test_neighbors_excludes_walls_and_boundaries(self):
        grid = [
            ".#.",
            "...",
            "..."
        ]

        result = neighbors(grid, (0, 0))

        self.assertEqual(
            result,
            [("DOWN", (1, 0))]
        )

    # Kiểm tra Start trùng Goal
    def test_start_equals_goal(self):
        grid = [
            "..."
        ]

        result = astar(grid, (0, 1), (0, 1))

        self.assertEqual(result, [])

    # Kiểm tra A* tìm đường ngắn nhất khi có vật cản
    def test_astar_shortest_path_around_wall(self):
        grid = [
            ".....",
            ".###.",
            "....."
        ]

        start = (1, 0)
        goal = (1, 4)

        result = astar(grid, start, goal)

        self.assertIsNotNone(result)

        # Đường ngắn nhất phải đi vòng qua tường
        self.assertEqual(len(result), 6)

        # Kiểm tra đường đi thực tế
        current = start

        directions = {
            "UP": (-1, 0),
            "RIGHT": (0, 1),
            "DOWN": (1, 0),
            "LEFT": (0, -1)
        }

        for action in result:
            dr, dc = directions[action]

            current = (
                current[0] + dr,
                current[1] + dc
            )

            row, col = current

            # Không được đi ra ngoài bản đồ
            self.assertTrue(
                0 <= row < len(grid)
            )

            self.assertTrue(
                0 <= col < len(grid[row])
            )

            # Không được đi xuyên tường
            self.assertNotEqual(
                grid[row][col],
                "#"
            )

        # Phải đến đúng đích
        self.assertEqual(current, goal)

    # Kiểm tra trường hợp không tồn tại đường đi
    def test_no_path(self):
        grid = [
            "...",
            "###",
            "..."
        ]

        result = astar(grid, (0, 0), (2, 2))

        self.assertIsNone(result)

    # Kiểm tra đường đi trên bản đồ trống
    def test_astar_open_grid(self):
        grid = [
            "....",
            "....",
            "...."
        ]

        result = astar(grid, (0, 0), (2, 3))

        self.assertIsNotNone(result)

        # Manhattan = 2 + 3 = 5
        self.assertEqual(len(result), 5)


if __name__ == "__main__":
    unittest.main()
