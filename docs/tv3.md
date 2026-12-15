# TV3 — Value Iteration, Tích hợp Agent & Tài liệu Ôn Vấn đáp

**Thành viên phụ trách:** Nguyễn Hoàng Phong (`PhongHoangNguyen` / `24020270@vnu.edu.vn`)  
**Nhánh đã thực hiện:** `feat/vi`, `feat/integration`, `release/final`

---

## 1. Giải thích thuật toán Value Iteration & Công thức Bellman

### Mô hình tối ưu
Bài toán Smart Warehouse được mô hình hóa dưới dạng Markov Decision Process (MDP) với:
- **Tập trạng thái:** `s = (row, col, carrying)`, trong đó `carrying ∈ {False, True}` cho mọi ô không phải tường `#`.
- **Tập hành động:** `A = ('UP', 'RIGHT', 'DOWN', 'LEFT')`.
- **Hàm chuyển & thưởng:** `transitions[(s, a)] = [(prob, next_state, reward, terminal), ...]`.

### Phương trình cập nhật Bellman đồng bộ
Ở mỗi vòng lặp, hàm giá trị trạng thái $V(s)$ được cập nhật đồng bộ qua bảng tạm `new_values`:

$$Q_k(s, a) = \sum_{(p, s', r, \text{term}) \in T(s,a)} p \cdot \Big(r + \mathbb{I}[\neg \text{term}] \cdot \gamma V_k(s')\Big)$$

$$V_{k+1}(s) = \max_{a \in A} Q_k(s, a)$$

- **Xử lý trạng thái kết thúc (`terminal = True`):** tuyệt đối **không** cộng $\gamma V(s')$ vì episode kết thúc ngay khi giao hàng thành công tại `G` (`carrying = True`); trạng thái terminal tự lặp với `reward = 0.0`, nên $V^*(\text{goal}) = 0.0$.
- **Điều kiện dừng:** $\max_s |V_{k+1}(s) - V_k(s)| \le \varepsilon$ (mặc định $\gamma = 0.99$, $\varepsilon = 10^{-6}$, `max_iterations = 1000`).
- **Trích xuất chính sách:** $\pi^*(s) = \arg\max_{a \in A} Q(s, a)$ theo thứ tự cố định `('UP', 'RIGHT', 'DOWN', 'LEFT')` để phá hòa tất định.

### Ví dụ tính tay (MDP 3 ô — khớp `tests/test_value_iteration.py`)
Xét 3 trạng thái thẳng hàng `(0,0,True) → (0,1,True) → (0,2,True)` (`Goal`), $\gamma = 0.9$, đi bình thường `-0.1`, vào Goal `+10.0`, va tường `-0.6`:
1. Khởi tạo $V_0 = 0$ tại mọi trạng thái.
2. **Vòng 1:** $V_1(0,1,\text{True}) = 10.0$; $V_1(0,0,\text{True}) = -0.1 + 0.9 \times 0 = -0.1$; $V_1(0,2,\text{True}) = 0.0$.
3. **Vòng 2:** $V_2(0,0,\text{True}) = -0.1 + 0.9 \times 10.0 = 8.9$.
4. **Vòng 3:** $\Delta = 0 \le 10^{-6}$, thuật toán hội tụ; policy trả về `'RIGHT'` cho cả `(0,0,True)` và `(0,1,True)`.

---

## 2. Tích hợp `agent.py` tự chứa & Lựa chọn bản nộp cuối

### Kiến trúc `agent.py`
- Chỉ sử dụng **thư viện chuẩn Python**, nhúng trực tiếp bộ mô hình hóa MDP từ `obs` (`_states`, `_is_terminal`, `_simulate_move`, `_transition_outcomes`) và bộ giải Value Iteration (`_expected_action_value`, `_extract_policy`, `_solve_value_iteration`).
- Trong `reset(obs)`, agent sinh bảng chuyển trạng thái từ `obs` và giải chính sách tối ưu một lần (mất khoảng **26–34 ms/map** cho lưới 8×8 với 104–110 trạng thái, hội tụ sau 53–67 vòng lặp ở `slip = 0.2`).
- Trong `act(obs)`, agent chỉ tra cứu từ điển `self.policy[(row, col, carrying)]` trong $O(1)$ (tự động lập kế hoạch lại nếu `grid`, `pickup`, `goal`, `slip_probability`, hoặc `rewards` thay đổi).

### Kiểm chứng trên bộ mã gốc sạch (Clean Starter Kit Verification)
Đã sao chép riêng `agent.py` cùng các file engine gốc (`core/__init__.py`, `core/environment.py`, `core/runner.py`, `evaluate.py` — không kèm `mdp.py`, `value_iteration.py`, `astar.py`) vào thư mục tạm độc lập và chạy:
```powershell
python evaluate.py --agent agent.py --seeds 10 --slip 0.2
```
Kết quả thu được khớp tuyệt đối với `results/improved_02.json`:
`30 episodes | success=100.0% | mean_reward=11.317 | mean_steps=18.33 | mean_steps_successful=18.33`

### Lý do chọn Value Iteration làm bản nộp cuối (`agent.py`)
1. Ở điều kiện đánh giá chuẩn `slip = 0.2` (30 lượt, 3 bản đồ), **Improved (VI)** vượt **Baseline (A\*)** trên **cả 3 bản đồ** về `mean_reward` (`11.317` so với `11.163`, tăng `+0.154`) và giảm nhẹ số bước trung bình (`18.33` so với `18.37`), đạt **100.0%** tỷ lệ thành công.
2. Khác với A\* chỉ tìm đường ngắn nhất rồi sửa sai bị động sau khi trượt, Value Iteration tính trước xác suất trượt `(1-p, p/2, p/2)` và chi phí va tường (`-0.50`) vào hàm giá trị kỳ vọng $Q(s, a)$.
3. Thời gian lập kế hoạch rất nhẹ (~30 ms mỗi episode), không cần huấn luyện trước và tổng quát hóa tự động cho mọi bản đồ lưới mới.

---

## 3. Minh chứng đóng góp cá nhân (TV3)

| Giai đoạn | Nhánh / PR | Commit chính | Nội dung thực hiện |
|---|---|---|---|
| Ngày 01 | `feat/vi` (PR #2) | `92d26cb` | Viết `value_iteration.py` (`expected_action_value`, `extract_policy`, `value_iteration`, `solve`) và 7 unit test độc lập trong `tests/test_value_iteration.py`. |
| Ngày 02 | `feat/integration` (PR #6) | `b9407f9`, `c373d16`, `a17df32`, `75a9412` | Kiểm thử chéo A\* (`tests/test_astar_cross.py`); tích hợp `agent.py` tự chứa + cập nhật `tests/test_environment.py`; viết `tests/test_integration.py`; khóa snapshot `experiments/improved_agent.py` và benchmark `results/improved_02.json`. |
| Ngày 03 | `release/final` | *(nhánh hiện tại)* | Viết `experiments/compare_agents.py` + `tests/test_compare_agents.py`, xuất `results/comparison_02.csv` & `results/comparison_02.png`; kiểm chứng `agent.py` trên bộ gốc sạch; soạn `docs/tv3.md`, `contributions.md`, ghép `slide_report.pdf` và đóng gói `AI_Warehouse_Group06.zip`. |

---

## 4. Ghi chú ôn vấn đáp nhanh (cả 3 module)

- **A\* (TV1):** Heuristic $h(n) = |r_1 - r_2| + |c_1 - c_2|$ là *admissible* và *consistent* trên lưới 4 hướng; replan khi `carrying` đổi hoặc vị trí thực tế lệch `expected_position` do trượt. Hạn chế: không biết `slip_probability`, dễ chọn đường sát tường/biên.
- **MDP (TV2):** Cần `carrying` trong state để bảo toàn tính chất Markov giữa 2 pha `S → P` và `P → G`. `shaping_weight` chỉ cộng khi `new_cargo == cargo` để tránh bước nhặt hàng tạo chênh lệch khoảng cách đột ngột. Các outcome trùng `(next_state, reward, terminal)` được cộng gộp xác suất, tổng luôn bằng `1.0`.
- **Value Iteration (TV3):** Nếu đổi `gamma` xuống thấp (ví dụ `0.1`), robot trở nên thiển cận và ngại đi đường dài; nếu tăng `epsilon` lên lớn (ví dụ `1.0`), thuật toán dừng sớm trước khi giá trị từ `Goal` lan hết bản đồ, dẫn tới policy sai.

### Bài tập tự thực hành tham số (trên nhánh luyện tập, không merge)
1. Thử đổi `gamma = 0.5` hoặc `epsilon = 1.0` trong `Agent.__init__` và chạy lại `evaluate.py --agent agent.py --seeds 10 --slip 0.2` để quan sát sự thay đổi của `mean_reward` và `mean_steps`.
2. Sau khi thử xong, hoàn tác bằng `git checkout -- agent.py`.
