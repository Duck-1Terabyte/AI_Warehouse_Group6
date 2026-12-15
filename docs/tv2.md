# TV2 — Báo cáo MDP, Thí nghiệm Độ trượt & Minh chứng Cá nhân

## 1. Slide: Mô hình hóa MDP (`mdp.py`)

### Biểu diễn bài toán
- **Không gian trạng thái:** `s = (row, col, carrying)` với `carrying ∈ {False, True}` cho mọi ô không phải vật cản (`#`).
  - Cần `carrying` trong state để phân biệt giai đoạn đi lấy hàng (`P`) và đi giao hàng (`G`) — nếu thiếu `carrying`, bài toán sẽ mất tính chất Markov.
- **Không gian hành động:** `A = {UP, RIGHT, DOWN, LEFT}`.
- **Trạng thái kết thúc (Terminal):** `carrying == True` và `(row, col) == goal`.
  - Tại terminal, `transition_outcomes` trả về tự lặp `[(1.0, state, 0.0, True)]` với `reward = 0.0` để Value Iteration không cộng dồn vô hạn giá trị tương lai.

### Hàm chuyển trạng thái & Phần thưởng
- **Xác suất trượt (`slip_probability = p`):**
  - Đi đúng hướng chọn: xác suất `1 - p`
  - Lệch vuông góc trái / phải: mỗi hướng `p / 2`
  - Các nhánh có cùng `(next_state, reward, terminal)` (ví dụ cùng va tường đứng yên) được gộp lại bằng cách cộng dồn xác suất, đảm bảo $\sum P(s' \mid s, a) = 1.0$.
- **Hàm thưởng (`obs['rewards']`):**
  - Mỗi bước: `-0.10` | Va tường/biên: `-0.50`
  - Nhặt hàng lần đầu tại `P`: `+2.00` | Giao hàng thành công tại `G`: `+10.00`
  - Reward shaping theo Manhattan (`±0.15`): chỉ áp dụng khi `new_cargo == cargo` để tránh gián đoạn nhân tạo tại bước nhặt hàng.

---

## 2. Slide: Thí nghiệm Độ trượt (`slip = 0.2` vs `slip = 0.4`)

### Thiết lập thực nghiệm
- **Bộ cấu hình cố định:** 3 bản đồ (`warehouse_a`, `warehouse_b`, `warehouse_c`) × 10 seeds (`0..9`) = **30 lượt / agent / mức slip** (tổng **60 lượt bổ sung** tại `slip = 0.4`, kết hợp với 60 lượt tại `slip = 0.2` từ Ngày 02 = 120 lượt).
- **Script thực nghiệm:** `experiments/slip_analysis.py`
- **Dữ liệu & Biểu đồ:**
  - `results/slip_baseline_04.json`, `results/slip_improved_04.json`
  - `results/slip_comparison.csv`, `results/slip_comparison.svg`

### Bảng kết quả thực nghiệm (dữ liệu chạy thật)

| Phiên bản | Slip | Episodes | Success Rate | Mean Reward | Mean Steps | Mean Steps (Successful) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline (A*) | 0.2 | 30 | 100.0% | 11.163 | 18.37 | 18.37 |
| Baseline (A*) | 0.4 | 30 | 100.0% | 8.057 | 28.43 | 28.43 |
| Improved (VI) | 0.2 | 30 | 100.0% | 11.317 | 18.33 | 18.33 |
| Improved (VI) | 0.4 | 30 | 100.0% | 7.943 | 28.57 | 28.57 |

### Nhận xét & Phân tích ảnh hưởng
1. **Độ tin cậy (Success Rate):** Cả Baseline (A* replanning) và Improved (Value Iteration) đều đạt **100.0%** thành công ngay cả khi xác suất trượt tăng gấp đôi lên `0.4` (trong giới hạn 100 bước).
2. **Số bước di chuyển tăng mạnh (~+55%):**
   - Baseline tăng từ `18.37` → `28.43` bước (`+10.06` bước).
   - Improved tăng từ `18.33` → `28.57` bước (`+10.24` bước).
   - Nguyên nhân: với `slip = 0.4`, trung bình cứ 5 bước thì có 2 bước robot trượt vuông góc ngoài ý muốn, buộc phải đi vòng hoặc đi lại.
3. **Phần thưởng trung bình giảm rõ rệt (~−3.1 đến −3.4 điểm):**
   - Baseline giảm từ `11.163` → `8.057` (`-3.106`).
   - Improved giảm từ `11.317` → `7.943` (`-3.374`).
   - Nguyên nhân: mỗi bước trượt vừa tốn thêm `-0.10` (step penalty), vừa dễ va tường (`-0.50`) hoặc đi xa mục tiêu (`-0.15` shaping).
4. **So sánh Baseline vs Improved:**
   - Ở `slip = 0.2`, Value Iteration nhỉnh hơn A* về `mean_reward` (`11.317` vs `11.163`) nhờ xét xác suất trượt trong kỳ vọng Bellman.
   - Ở `slip = 0.4`, mức nhiễu rất cao khiến cả hai đều chịu ảnh hưởng nặng; Value Iteration có xu hướng chọn lộ trình né tường thận trọng hơn nên số bước nhỉnh hơn một chút (`28.57` vs `28.43`) trên tập 10 seeds này.

---

## 3. Minh chứng đóng góp cá nhân (TV2 — `Duck-1Terabyte`)

- **Ngày 01 (Nhánh `feat/mdp`, commit `dd0ff61`):**
  - Cài đặt `mdp.py` (`states`, `is_terminal`, `_simulate_move`, `transition_outcomes`).
  - Viết `tests/test_mdp.py` đối chiếu khớp 100% với `Warehouse.transition_outcomes` trên cả 3 bản đồ ở `slip = 0.0, 0.2, 1.0`.
- **Ngày 02 (Nhánh `test/vi-review`, commit `2d07325`):**
  - Kiểm thử chéo `value_iteration.py` của TV3 trong `tests/test_vi_cross.py` (tính tay Bellman trên lưới `SPG`, kiểm tra terminal, `max_iterations`, và chạy end-to-end 3 bản đồ).
  - Chuẩn bị `experiments/slip_analysis.py`.
- **Ngày 03 (Nhánh `experiment/slip`):**
  - Hoàn thiện `experiments/slip_analysis.py` xuất bảng CSV và biểu đồ SVG (`results/slip_comparison.svg`).
  - Chạy đủ 60 lượt bổ sung ở `slip = 0.4` (`results/slip_baseline_04.json`, `results/slip_improved_04.json`), tổng hợp phân tích và slide vào `docs/tv2.md`.
