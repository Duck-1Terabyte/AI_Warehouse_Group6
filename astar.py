
import heapq
from itertools import count


# Các hướng di chuyển: (tên hành động, thay đổi hàng, thay đổi cột)
DIRECTIONS = (
    ("UP", (-1, 0)),
    ("RIGHT", (0, 1)),
    ("DOWN", (1, 0)),
    ("LEFT", (0, -1)),
)

def is_walkable(grid, pos):
    row, col = pos

    return (
        0 <= row < len(grid)
        and 0 <= col < len(grid[row])
        and grid[row][col] != "#"
    )

def manhattan(a, b):
    """Tính khoảng cách Manhattan giữa hai tọa độ."""
    row_distance = abs(a[0] - b[0])
    col_distance = abs(a[1] - b[1])

    return row_distance + col_distance


def neighbors(grid, pos):
    """Trả về các ô lân cận hợp lệ và hành động tương ứng."""
    row, col = pos

    valid_neighbors = []

    for action, (dr, dc) in DIRECTIONS:
        next_row = row + dr
        next_col = col + dc

        # Kiểm tra ô có nằm trong bản đồ không
        if not (0 <= next_row < len(grid) and
                0 <= next_col < len(grid[next_row])):
            continue

        # Không đi vào tường
        if grid[next_row][next_col] == "#":
            continue

        valid_neighbors.append(
            (action, (next_row, next_col))
        )

    return valid_neighbors


def astar(grid, start, goal):
    """Tìm đường đi ngắn nhất từ start đến goal bằng A*."""

    if not is_walkable(grid, start):
        return None

    if not is_walkable(grid, goal):
        return None

    start = tuple(start)
    goal = tuple(goal)

    # Khởi tạo Priority Queue
    frontier = []
    tie_breaker = count()

    # Lưu chi phí thực tế và vị trí cha
    g_score = {start: 0}
    came_from = {}

    # Đưa vị trí xuất phát vào hàng đợi
    heapq.heappush(
        frontier,
        (manhattan(start, goal), next(tie_breaker), 0, start)
    )

    # Bắt đầu quá trình tìm kiếm
    while frontier:

        _, _, current_g, current = heapq.heappop(frontier)

        # Bỏ qua phần tử đã lỗi thời
        if current_g != g_score.get(current):
            continue

        # Nếu đã đến đích, truy vết đường đi
        if current == goal:
            actions = []

            while current != start:
                previous, action = came_from[current]

                actions.append(action)
                current = previous

            actions.reverse()

            return actions

        # Khám phá các ô lân cận
        for action, next_pos in neighbors(grid, current):

            tentative_g = current_g + 1

            # Chỉ cập nhật nếu tìm được đường tốt hơn
            if tentative_g < g_score.get(next_pos, float("inf")):

                g_score[next_pos] = tentative_g

                came_from[next_pos] = (current, action)

                f_score = tentative_g + manhattan(next_pos, goal)

                heapq.heappush(
                    frontier,
                    (
                        f_score,
                        next(tie_breaker),
                        tentative_g,
                        next_pos
                    )
                )

    # Không tìm thấy đường đi
    return None
