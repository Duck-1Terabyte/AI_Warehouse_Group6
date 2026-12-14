
"""
Baseline Agent sử dụng A* Pathfinding.

Chiến lược:
1. Nếu chưa lấy hàng: đi đến pickup.
2. Nếu đã lấy hàng: đi đến goal.
3. Lưu lại đường đi để tránh chạy A* liên tục.
4. Nếu robot bị trượt: lập kế hoạch lại.
5. Nếu trạng thái carrying thay đổi: lập kế hoạch lại.
6. Nếu bản đồ thay đổi: lập kế hoạch lại.
"""

from astar import astar


ACTIONS = ("UP", "RIGHT", "DOWN", "LEFT")

# Mỗi hành động tương ứng với thay đổi tọa độ (row, col)
DELTAS = {
    "UP": (-1, 0),
    "RIGHT": (0, 1),
    "DOWN": (1, 0),
    "LEFT": (0, -1),
}


class Agent:

    def __init__(self):
        self.reset(None)

    def reset(self, obs):
        """Khởi tạo Agent cho một episode mới."""

        self.last_observation = obs

        # Đường đi A* đã tìm được
        self.path = None

        # Mục tiêu của kế hoạch hiện tại
        self.planned_target = None

        # Trạng thái mang hàng khi lập kế hoạch
        self.planned_carrying = None

        # Bản đồ tại thời điểm lập kế hoạch
        self.planned_grid = None

        # Vị trí robot dự kiến đến sau hành động vừa chọn
        self.expected_position = None

    def act(self, obs):
        """
        Chọn hành động dựa trên observation hiện tại.

        Chỉ tính lại A* khi:
        - Chưa có kế hoạch.
        - Mục tiêu thay đổi.
        - Trạng thái carrying thay đổi.
        - Bản đồ thay đổi.
        - Robot bị trượt hoặc không đến vị trí dự kiến.
        """

        # =====================================
        # 1. Đọc trạng thái hiện tại
        # =====================================

        grid = tuple(obs["grid"])

        position = tuple(obs["position"])

        carrying = obs["carrying"]

        # Chọn mục tiêu theo trạng thái mang hàng
        if carrying:
            target = tuple(obs["goal"])
        else:
            target = tuple(obs["pickup"])

        # =====================================
        # 2. Kiểm tra có cần lập kế hoạch lại?
        # =====================================

        needs_replan = (
            self.path is None
            or target != self.planned_target
            or carrying != self.planned_carrying
            or grid != self.planned_grid
        )

        # Kiểm tra robot có đi đúng vị trí dự kiến không
        if not needs_replan and self.expected_position is not None:

            if position == self.expected_position:

                # Robot đi đúng kế hoạch.
                # Loại bỏ hành động vừa thực hiện khỏi path.
                if self.path:
                    self.path.pop(0)

            else:

                # Robot bị trượt hoặc không đến vị trí dự kiến.
                # Phải lập kế hoạch lại từ vị trí thực tế.
                needs_replan = True

        # =====================================
        # 3. Chạy A* nếu cần thiết
        # =====================================

        if needs_replan:

            self.path = astar(
                grid,
                position,
                target
            )

            # Lưu thông tin của kế hoạch mới
            self.planned_target = target
            self.planned_carrying = carrying
            self.planned_grid = grid

            # Xóa vị trí dự kiến của kế hoạch cũ
            self.expected_position = None

        # =====================================
        # 4. Chọn hành động tiếp theo
        # =====================================

        if self.path:

            # Lấy hành động đầu tiên trong đường đi
            action = self.path[0]

            # Tính vị trí robot dự kiến đến
            dr, dc = DELTAS[action]

            self.expected_position = (
                position[0] + dr,
                position[1] + dc
            )

            self.last_observation = obs

            return action

        # =====================================
        # 5. Phương án dự phòng
        # =====================================

        self.expected_position = None

        self.last_observation = obs

        # Nếu không tìm được đường hoặc đã ở đích,
        # vẫn phải trả về một hành động hợp lệ.
        available_actions = obs.get("actions", ACTIONS)

        if available_actions:
            return available_actions[0]

        return ACTIONS[0]
