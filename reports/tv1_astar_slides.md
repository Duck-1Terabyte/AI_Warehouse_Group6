# Bản Nháp Slide Thuyết Trình – TV1: A* Tìm Đường & Baseline Agent

> **Dự án:** Smart Warehouse AI\
> **Phân công:** TV1 – Thuật toán A\* tìm đường và Baseline Agent\
> **Nguồn kiểm chứng:** `astar.py`, `experiments/baseline_agent.py`, `tests/test_astar.py`, `tests/test_astar_cross.py`, `results/baseline_02.json`, `results/baseline_02_summary.csv`, `results/audit/baseline_slip_00.json`, `results/audit/baseline_02_worst_replay.json`, `results/audit/baseline_02.meta.json`.

---

## Slide 1: Bài Toán Smart Warehouse & Vai Trò Của A*

### Nội dung trình chiếu
- **Bối cảnh bài toán:**
  - Môi trường lưới 8×8 (`warehouse_a`, `warehouse_b`, `warehouse_c`) gồm: điểm xuất phát `S`, điểm lấy hàng `P`, điểm giao hàng `G`, vật cản `#`, và ô trống `.`.
  - Nhiệm vụ 2 pha: đi từ **`S → P`** (lấy hàng, `carrying = False → True`) rồi từ **`P → G`** (giao hàng) trong tối đa **100 bước**.
  - 4 hành động hợp lệ: `UP`, `RIGHT`, `DOWN`, `LEFT`.
- **Cơ chế môi trường cần phân biệt rõ:**
  - **Trượt ngẫu nhiên (`slip_probability = 0.20`):** Robot đi đúng hướng yêu cầu với xác suất **80%**, nhưng có **10%** lệch sang trái vuông góc và **10%** lệch sang phải vuông góc (`core/environment.py`).
  - **Va tường / biên (`collision`):** Nếu hướng di chuyển *thực tế* đâm vào `#` hoặc ra ngoài lưới, robot **đứng yên tại ô cũ** và chịu phạt thêm **`-0.50`** (tổng `-0.60` tính cả `-0.10` phí bước).
- **Vai trò của A\* (TV1):**
  - Đóng vai trò **Baseline chuẩn** cho toàn nhóm: tìm đường đi ngắn nhất theo số bước trên lưới, né vật cản tĩnh `#`, dễ kiểm chứng tính đúng đắn.
  - Tạo mốc so sánh định lượng rõ ràng để đánh giá mức độ cải thiện của phiên bản nâng cao (MDP / Value Iteration).

### Đề xuất hình ảnh / sơ đồ
- **Hình minh họa bản đồ 8×8** (`warehouse_a` hoặc `warehouse_b`) đánh dấu màu cho `S`, `P`, `G`, `#`, kèm 2 mũi tên nét đứt: Pha 1 (`S → P`) và Pha 2 (`P → G`).
- **Sơ đồ xác suất trượt nhỏ ở góc slide:** 1 ô robot ở giữa với 3 mũi tên: thẳng `80%`, lệch trái vuông góc `10%`, lệch phải vuông góc `10%`.

### Gợi ý thuyết trình & vấn đáp
- *Điểm nhấn cần nói rõ:* A\* không đi xuyên tường vì `neighbors()` đã loại bỏ mọi ô `#` và biên; tuy nhiên trong môi trường có trượt, **trượt ngẫu nhiên** có thể đẩy robot vào tường/biên gây **va tường** ngoài ý muốn.

---

## Slide 2: Heuristic Manhattan và Công Thức $g(n), h(n), f(n)$

### Nội dung trình chiếu
- **Khoảng cách Manhattan (`manhattan(a, b)` trong `astar.py`):**
  $$h(n) = |r_n - r_{\text{goal}}| + |c_n - c_{\text{goal}}|$$
  - Phù hợp tuyệt đối với lưới 4 hướng (`UP`, `RIGHT`, `DOWN`, `LEFT`), không đi chéo.
- **Hàm đánh giá của A\* tại mỗi ô $n$:**
  $$f(n) = g(n) + h(n)$$
  - $g(n)$: Chi phí thực tế (số bước đi) từ điểm xuất phát đến ô $n$; mỗi bước sang ô lân cận hợp lệ cộng thêm `1` (`tentative_g = current_g + 1`).
  - $h(n)$: Chi phí ước lượng tối thiểu từ ô $n$ tới mục tiêu hiện tại (`P` hoặc `G`).
  - $f(n)$: Tổng chi phí ước lượng của đường đi đi qua ô $n$.
- **Tính chất tối ưu trong môi trường xác định (`slip = 0.0`):**
  - **Admissible (không đánh giá quá cao):** Khoảng cách Manhattan là khoảng cách tối ưu trên lưới 4 hướng **khi bỏ qua vật cản**; khi có vật cản `#`, đường đi thực tế chỉ có thể **dài hơn hoặc bằng**, nên $h(n) \le h^*(n)$ luôn đúng.
  - **So với Euclidean:** Khoảng cách Euclidean cũng **admissible** ($\sqrt{\Delta r^2 + \Delta c^2} \le |\Delta r| + |\Delta c| \le h^*(n)$), nhưng **ít informed hơn** trên lưới 4 hướng nên **có thể mở rộng nhiều nút hơn**.
  - **Consistent (nhất quán):** Di chuyển 1 ô làm Manhattan thay đổi tối đa `1`.
  - **Hệ quả:** Khi `slip = 0.0`, A\* luôn tìm ra đường đi **ngắn nhất theo số bước** (kiểm chứng bằng `tests/test_astar.py` và `tests/test_astar_cross.py`).

### Đề xuất hình ảnh / sơ đồ
- **Sơ đồ lưới 5×3 minh họa** (lấy trực tiếp ví dụ tường chắn trong `tests/test_astar.py`: `start=(1,0)`, `goal=(1,4)`, tường ở `(1,1..3)`), ghi nhãn bộ số `(g, h, f)` lên vài ô tiêu biểu trên đường đi vòng dài 6 bước.
- **Hộp công thức nổi bật** hiển thị $f(n) = g(n) + h(n)$ và $h(n) = |r_1 - r_2| + |c_1 - c_2|$.

### Gợi ý thuyết trình & vấn đáp
- *Câu hỏi vấn đáp thường gặp:* "Tại sao chọn Manhattan thay vì Euclidean?" → Trả lời: Cả hai đều **admissible**, nhưng Manhattan chính là khoảng cách tối ưu khi bỏ qua vật cản trên lưới 4 hướng (vật cản chỉ làm đường thực tế dài hơn hoặc bằng). Euclidean nhỏ hơn nên **ít informed hơn** và **có thể mở rộng nhiều nút hơn** so với Manhattan.

---

## Slide 3: Triển Khai A* & Cơ Chế Replanning Khi Lấy / Giao Hàng

### Nội dung trình chiếu
- **Cấu trúc thuật toán trong `astar.py`:**
  - `is_walkable(grid, pos)`: Kiểm tra ô nằm trong lưới và khác `#`, trả về `bool` (`True`/`False`).
  - `neighbors(grid, pos)`: Duyệt 4 hướng theo thứ tự `DIRECTIONS = (UP, RIGHT, DOWN, LEFT)`, lọc bỏ biên và vật cản `#`.
  - `astar(grid, start, goal)`: Dùng **Priority Queue (`heapq`)** với tuple `(f_score, next(tie_breaker), tentative_g, next_pos)`:
    - `tie_breaker = itertools.count()` giúp phá hòa ổn định (FIFO) khi các ô có cùng `f_score`.
    - Lazy deletion (`if current_g != g_score.get(current): continue`) bỏ qua bản ghi cũ trong heap mà không cần xóa giữa hàng đợi.
    - Giá trị trả về: `None` nếu `start`/`goal` không hợp lệ hoặc không tìm được đường; `[]` nếu `start == goal`; `list[str]` (truy vết ngược qua `came_from`, ví dụ `['RIGHT', 'DOWN', ...]`) nếu tìm được đường đi.
- **Chiến lược quản lý kế hoạch & Replanning trong `experiments/baseline_agent.py`:**
  - **Tách 2 pha mục tiêu:** `carrying == False` → mục tiêu là `pickup (P)`; `carrying == True` → mục tiêu là `goal (G)`.
  - **Cache đường đi (`self.path`):** Không chạy lại A\* ở mọi bước nếu robot đi đúng dự kiến (`position == self.expected_position` → `self.path.pop(0)`).
  - **Chỉ lập kế hoạch lại (`needs_replan = True`) khi:**
    1. Chưa có kế hoạch (`self.path is None`).
    2. Chuyển pha lấy hàng → giao hàng (`carrying` hoặc `target` thay đổi).
    3. Bản đồ thay đổi (`grid != self.planned_grid`).
    4. **Robot bị trượt hoặc va tường đứng yên** (`position != self.expected_position`) → gọi lại `astar(grid, position, target)` từ vị trí thực tế.
  - **Fallback an toàn:** Nếu không tìm thấy đường (`self.path` là `None` hoặc rỗng), vẫn trả về hành động hợp lệ đầu tiên trong `obs["actions"]` để không vi phạm giao diện `Agent`.

### Đề xuất hình ảnh / sơ đồ
- **Lưu đồ (Flowchart) vòng lặp `act(obs)`:**
  `Đọc obs (pos, carrying)` → `Xác định target (P/G)` → `Kiểm tra đổi pha hoặc pos != expected_pos?` → (Có: `Chạy lại A*` / Không: `pop(0) bước cũ`) → `Cập nhật expected_pos & trả về action`.
- **Khối kiểm thử:** Nêu ngắn gọn kết quả kiểm thử đơn vị & kiểm thử chéo (`tests/test_astar.py`: 6 test cases; `tests/test_astar_cross.py`: 5 test cases kiểm tra cả replan sau trượt và chuyển pha).

### Gợi ý thuyết trình & vấn đáp
- *Câu hỏi vấn đáp thường gặp:* "Nếu robot bị trượt nhưng vẫn ở ô hợp lệ thì Agent biết bằng cách nào?" → Trả lời: Sau mỗi hành động, `baseline_agent.py` lưu `expected_position = (r + dr, c + dc)`. Ở bước kế tiếp, nếu `obs["position"] != expected_position`, Agent phát hiện sai lệch và lập tức gọi lại `astar()` từ vị trí mới.

---

## Slide 4: Thiết Kế Thực Nghiệm & Kết Quả Baseline

### Nội dung trình chiếu
- **Cấu hình thực nghiệm chuẩn (tái lập được 100%):**
  - Đánh giá trên **3 bản đồ** (`warehouse_a`, `warehouse_b`, `warehouse_c`) × **10 seeds** (`0..9`) = **30 episodes / cấu hình**.
  - Kiểm chứng toàn vẹn (`results/audit/baseline_02.meta.json`): chạy lại khớp **byte-identical** (`SHA-256` của `results/baseline_02.json` không đổi; lưu hash của cả `baseline_agent.py` và `astar.py`).
- **So sánh tổng thể giữa môi trường xác định (`slip = 0.0`) và ngẫu nhiên (`slip = 0.2`):**

| Cấu hình | Episodes | Success Rate | Mean Reward | Mean Steps | Mean Steps (Success) |
|---|---:|---:|---:|---:|---:|
| **Baseline A\* (`slip = 0.0`)** | 30 | **100.0%** | **12.550** | **14.00** | **14.00** |
| **Baseline A\* (`slip = 0.2`)** | 30 | **100.0%** | **11.163** | **18.37** | **18.37** |
| *Chênh lệch do trượt (`0.2` vs `0.0`)* | — | *0.0%* | **-1.387** | **+4.37** | **+4.37** |

- **Phân tích theo từng bản đồ (`results/baseline_02_summary.csv` & `results/audit/baseline_slip_00.json`):**

| Bản đồ | Steps (`slip 0.0`) | Mean Steps (`slip 0.2`) | Reward (`slip 0.0`) | Mean Reward (`slip 0.2`) | Min Reward (`slip 0.2`) |
|---|---:|---:|---:|---:|---:|
| `warehouse_a` | 13.00 | 17.00 (+4.00) | 12.500 | 11.500 (-1.000) | 9.90 |
| `warehouse_b` | 15.00 | **20.40 (+5.40)** | 12.600 | **10.960 (-1.640)** | **9.00** |
| `warehouse_c` | 14.00 | 17.70 (+3.70) | 12.550 | 11.030 (-1.520) | 9.35 |

- **Nhận xét chính:**
  - Nhờ cơ chế **replanning**, Baseline A\* vẫn đạt **100% thành công** trên cả 30/30 lượt chạy ở `slip = 0.2`.
  - Tuy nhiên, nhiễu trượt làm tăng trung bình **+4.37 bước** và giảm **-1.387 reward**; trong đó **`warehouse_b` chịu ảnh hưởng nặng nhất** (mean steps `20.40`, mean reward `10.960`).

### Đề xuất hình ảnh / sơ đồ
- **Chèn trực tiếp 2 biểu đồ đã có sẵn trong repo:**
  - `results/baseline_02_reward.png` (Mean Reward theo bản đồ).
  - `results/baseline_02_steps.png` (Mean Steps theo bản đồ).
- **Hoặc biểu đồ cột nhóm (Grouped Bar Chart)** đặt cạnh nhau `slip = 0.0` và `slip = 0.2` cho cả 3 bản đồ để thấy ngay độ sụt giảm reward và độ tăng số bước.

### Gợi ý thuyết trình & vấn đáp
- *Điểm nhấn:* Giải thích vì sao `mean_steps == mean_steps_successful` (`18.37` ở `slip 0.2` và `14.00` ở `slip 0.0`) — bởi vì không có episode nào thất bại (`30/30` thành công).

---

## Slide 5: Phân Tích Case Thấp Nhất – Replay `warehouse_b`, `seed = 0`

### Nội dung trình chiếu
- **Đối chiếu cùng `warehouse_b`, `seed = 0` qua dữ liệu thực nghiệm:**
  - `slip = 0.0` (`results/audit/baseline_slip_00.json`): **Thành công**, **`15` bước**, tổng reward **`12.6`**.
  - `slip = 0.2` (`results/baseline_02.json` & `results/audit/baseline_02_worst_replay.json`): **Thành công**, **`21` bước** (**+6 bước**), tổng reward **`9.0`** (**-3.60 reward**).
- **Phân biệt dữ liệu log ghi nhận và phần suy luận từ bản đồ:**
  - **Cấp trajectory (từng frame):** `position`, `carrying`, `action`, `reward`, `total_reward`, `success`.
  - **Cấp episode:** `map`, `seed`, `success`, `steps`, `total_reward`, `trajectory`.
  - **Giới hạn dữ liệu:** Trajectory không lưu hướng di chuyển thực tế. Hướng trượt chỉ có thể được suy luận từ vị trí, hành động, reward và cấu trúc bản đồ.
- **Diễn biến 6 bước xảy ra va chạm do trượt trong replay:**
  1. **Bước 1 – tại `(0, 0)`:** Log ghi `action = RIGHT`, `position` vẫn `(0, 0)`, `reward = -0.60`. Vì ô `(1, 0)` trống còn phía trên là biên bản đồ, suy luận từ bản đồ là robot trượt lên biên trên gây va chạm; Agent replan và tiếp tục đi `RIGHT`.
  2. **Bước 11 – tại `(3, 6)` (sát `P (4, 6)`):** Log ghi `action = DOWN`, `position` vẫn `(3, 6)`, `reward = -0.60`. Vì ô `(3, 7)` trống còn `(3, 5)` là tường `#`, suy luận từ bản đồ là robot trượt sang trái vào `# (3, 5)`. Bước 12 đi `DOWN` thành công tới `P (4, 6)` (`+1.90`), chuyển pha sang `G (7, 4)`.
  3. **Bước 17 → 20 (4 lần liên tiếp) – tại `(7, 5)` (sát `G (7, 4)`):**
     - Log ghi `action = LEFT`, `position` giữ nguyên `(7, 5)`, `reward = -0.60` trong 4 bước liên tiếp (tổng mất `4 × (-0.60) = -2.40`, `total_reward` tụt từ `+1.35` xuống `-1.05`).
     - Trên bản đồ, ô `(7, 5)` bị kẹp giữa tường `#` ở `(6, 5)` và biên dưới nên **cả hai hướng trượt vuông góc (`UP` và `DOWN`) đều dẫn tới va chạm** (tổng xác suất va chạm `20%/bước`). Do đó, từ trajectory **chỉ kết luận được đã xảy ra 4 lần va chạm liên tiếp**, **không khẳng định hướng trượt cụ thể** (`UP` hay `DOWN`) ở từng bước.
  4. **Bước 21 – tại `(7, 5)`:** Log ghi `action = LEFT` → tới `G (7, 4)` (`+10.05`, `success = true`), chốt tổng reward **`9.0`**.
- **Kết luận phân tách nguyên nhân:**
  - **Không phải lỗi A\* chọn đâm tường:** Mọi `action` A\* đưa ra đều hướng tới ô trống hợp lệ.
  - **Nguyên nhân – hệ quả:** **Trượt ngẫu nhiên** tại các ô sát tường/biên gây ra **6 lần va chạm** (`6 × (-0.60) = -3.60`), giải thích trọn vẹn chênh lệch từ `12.6` (`15` bước) xuống `9.0` (`21` bước).

### Đề xuất hình ảnh / sơ đồ
- **Bản đồ lưới `warehouse_b` vẽ lại quỹ đạo thực tế** của `seed = 0`, đánh dấu đỏ 3 vị trí xảy ra va chạm (`reward = -0.60`):
  - `(0, 0)` (×1, bước 1)
  - `(3, 6)` (×1, bước 11)
  - `(7, 5)` (**×4 liên tiếp**, bước 17–20 — khoanh tròn vị trí kẹp giữa `# (6, 5)` và biên dưới).
- **Biểu đồ đường (Line Chart) `total_reward` theo từng bước (step 0 → 21):** Thấy rõ 3 đoạn sụt bậc thang (`-0.60` ở bước 1, `-0.60` ở bước 11, chuỗi 4 bậc tụt sâu `-2.40` ở bước 17–20) rồi tăng vọt ở bước 12 (`+1.90`) và bước 21 (`+10.05`).

### Gợi ý thuyết trình & vấn đáp
- *Điểm ăn điểm trước giảng viên:* Khi nói về bước 17–20 tại `(7, 5)`, chủ động nhấn mạnh: "Trajectory chỉ ghi `action`, `position`, `reward` nên ở `(7, 5)` — nơi cả phía trên `# (6, 5)` lẫn phía dưới (biên lưới) đều là vật cản — ta chỉ kết luận chắc chắn có 4 lần va chạm liên tiếp do trượt chứ không đoán hướng trượt cụ thể."

---

## Slide 6: Hạn Chế Của Baseline A* & Hướng Cải Thiện

### Nội dung trình chiếu
- **3 hạn chế cốt lõi của Baseline A\* (đã quan sát từ code & thực nghiệm):**
  1. **Mù trước xác suất trượt (`slip-unaware`):** A\* giả định mọi bước đi đều thành công 100% với chi phí bằng nhau (`+1`), không mô hình hóa xác suất chuyển trạng thái `(0.8, 0.1, 0.1)`.
  2. **Không né các ô/hành lang rủi ro cao:** A\* có thể chọn đường đi **sát tường, sát biên, hoặc kẹp giữa 2 vật cản** (như `(7, 5)` trên `warehouse_b`) chỉ vì đường đó ngắn nhất hoặc hòa `f_score`, làm tăng nguy cơ trượt va chạm (`-0.50`).
  3. **Phản ứng bị động theo độ dài đường đi:** Chỉ tối ưu số bước ngắn nhất và replan *sau khi* đã trượt/chịu phạt, chưa tối ưu chủ động theo kỳ vọng reward.
- **Hướng cải thiện (phân biệt rõ lý thuyết và thực nghiệm):**
  - **Khả năng lý thuyết:**
    1. *Risk-aware A\*:* Cộng thêm chi phí phạt vào cạnh/ô có tường hoặc biên ở hướng vuông góc để ưu tiên đường đi thoáng hơn.
    2. *MDP & Value Iteration:* Mô hình hóa trực tiếp xác suất chuyển trạng thái $P(s' \mid s, a)$ và hàm thưởng $R(s, a, s')$; **về mặt lý thuyết**, có khả năng tìm chính sách tối ưu $\pi^*(s)$ tối đa hóa **tổng reward kỳ vọng (expected return)** thay vì chỉ tối thiểu số bước.
  - **Phạm vi kết quả đã thực nghiệm trong phần TV1:**
    - Hiện tại phần TV1 mới chỉ đo đạc và xác nhận kết quả thực nghiệm cho **Baseline A\*** (`slip = 0.0`: `12.550` reward / `14.00` bước; `slip = 0.2`: `11.163` reward / `18.37` bước).
    - Mức cải thiện thực tế của MDP / Value Iteration (hoặc các biến thể cải tiến khác) cần được **đối chiếu bằng kết quả thực nghiệm cụ thể** trên cùng bộ chuẩn `evaluate.py` (3 maps × 10 seeds, `slip = 0.2`) ở phần trình bày tiếp theo của nhóm.

### Đề xuất hình ảnh / sơ đồ
- **Bảng/Sơ đồ so sánh 2 cột (định tính / cơ chế):**
  - *Cột trái (Baseline A\* – Phản ứng bị động):* Tối ưu số bước ngắn nhất → dễ đi sát tường → trượt mới replan.
  - *Cột phải (MDP / Value Iteration – Hướng cải tiến lý thuyết):* Mô hình hóa `slip = 0.2` → tối ưu expected return → kỳ vọng né vùng dễ va chạm.
- **Hình minh họa trực quan 2 đường đi** cạnh nhau: đường ngắn nhưng sát tường (A\*) vs. đường thoáng hai bên (minh họa ý tưởng cải thiện).

### Gợi ý thuyết trình & vấn đáp
- *Câu kết chốt phần TV1 chuyển tiếp sang thành viên tiếp theo:* "Baseline A\* đã hoàn thành vai trò mốc chuẩn với 100% tỷ lệ thành công (`11.163` reward, `18.37` bước ở `slip = 0.2`). Từ phân tích replay `warehouse_b / seed 0`, về lý thuyết MDP có thể tối ưu expected return trước xác suất trượt — và phần tiếp theo của nhóm sẽ trình bày kết quả thực nghiệm thực tế để kiểm chứng mức cải thiện này."
