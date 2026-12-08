# Báo cáo Lab 22: Post-Training RLVR (GRPO và DAPO trên Qwen3.5-2B)

## 1. Thiết lập thí nghiệm, phần cứng và dữ liệu

Bài thực hành huấn luyện tăng cường dựa trên kiểm chứng (`RLVR`) cho mô hình `Qwen/Qwen3.5-2B` (revision `091f97b044f7c14842fb1d7d7fb3fc4eb2e6fd39`) bằng LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`) trên tác vụ tính toán tồn kho tiếng Việt. Vì tại thời điểm chạy Google Colab trả lỗi `AssignFailure` (không còn GPU trống) cho cả A100 và L4, toàn bộ quá trình huấn luyện và sinh mẫu được thực hiện trên **Tesla T4 (`sm_75`, 15 GB VRAM)** với cờ `--precision auto`, tự động chọn `fp16` (`trl==1.19.0`, `peft==0.22.0`, `torch==2.14.1+cu130`).

Dữ liệu được chia bằng `python run.py make-data --seed 22`:
- Tập ứng viên `train_pool` (1200 bài từ 4 họ `pack_damage`, `restock`, `shortfall`, `three_batches`): lấy **240 bài** cho `train_grpo` (chọn đều theo thứ tự gốc) và **240 bài** cho `train_dapo` (ưu tiên nhóm bài có xác suất đúng của mô hình gốc nằm quanh vùng bất định cao `0 < p < 1` để giảm xác suất tất cả mẫu trong nhóm cùng đúng hoặc cùng sai).
- Nhờ cách lọc này, tỷ lệ nhóm zero-std dự đoán trước huấn luyện trong `results/calibration.json` giảm từ **`0.4227`** (`train_grpo`) xuống **`0.0277`** (`train_dapo`).
- Tập thẩm định trong phân phối `dev`: **160 bài** (40 bài mỗi họ trong 4 họ quen thuộc).
- Tập kiểm thử ngoài phân phối `heldout`: **200 bài** thuộc 2 họ chưa từng xuất hiện khi train (`two_channels` và `two_sites`, mỗi họ 100 bài).

Thời gian chạy thực tế trên Tesla T4 (`fp16`):
- Huấn luyện `grpo` (60 bước): **986.01 giây** (~16 phút 26 giây), VRAM đỉnh **5.59 GB**.
- Huấn luyện `dapo` (60 bước + Dynamic Sampling): **1295.30 giây** (~21 phút 35 giây), VRAM đỉnh **5.83 GB**.
- Sinh `dev` (`n=4` mẫu lấy mẫu ở `temperature=0.8` + `1` mẫu greedy, `max_new_tokens=128`, `batch_size=12`, tổng 2400 dòng): `base` 146.70s, `grpo` 198.68s, `dapo` 147.47s.
- Sinh `heldout` (cùng cấu hình giải mã, tổng 3000 dòng): `base` 204.85s, `grpo` 293.47s, `dapo` 236.05s.

---

## 2. Hàm kiểm chứng, phần thưởng và hàm mục tiêu (CP2)

Để tránh mô hình ăn gian định dạng như `weak_verifier` (vốn dùng regex tìm con số gần nhất xuất hiện trong văn bản), `verify_final_line` trong `rlvr/verifiers.py` ép buộc toàn bộ completion phải không bị cắt ngang (`truncated=False`) và kết thúc bằng đúng dòng cuối `Đáp số: <số nguyên>`, không kèm đơn vị, dấu chấm hay văn bản thừa.

Cấu hình hai profile trong `rlvr/profiles.py` chỉ khác nhau đúng ở các cơ chế cốt lõi của GRPO và DAPO (cùng `G=8`, `lr=2e-5`, `max_completion_length=128`, `max_steps=60`, `num_iterations=2`, `beta=0.0`):
- **GRPO**: `loss_type="grpo"` (chia trung bình đều theo độ dài từng chuỗi `1/|o_i|`), clip đối xứng `epsilon=epsilon_high=0.2`, `mask_truncated_completions=False`, chỉ dùng 2 reward `[correctness_reward, format_reward]` với trọng số `[1.0, 1.0]`.
- **DAPO**: `loss_type="dapo"` (gộp loss trên tổng số token hợp lệ toàn batch, loại thiên lệch độ dài), Clip-Higher `epsilon=0.2`, `epsilon_high=0.28` để mở rộng không gian tăng xác suất cho token ít gặp có advantage dương, `mask_truncated_completions=True`, thêm `overlong_penalty` (phạt tuyến tính mềm từ token thứ 100 đến 128) và bật online `DynamicSampler` (`need=4`, `max_rounds=3`).

**Khắc phục lỗ hổng verifier (mục 5 phân tích sâu):** Trong quá trình kiểm tra, tôi bổ sung một mẫu khai thác mới vào `student_tests/test_reward_regression.py`: câu trả lời kết thúc bằng dấu chấm câu (`"Tồn ròng là 40 + 2 = 42.\nĐáp số: 42."`, gán tên `trailing_period`). Khi chạy hàm yếu, `42` bị cắt nhầm là đúng; còn `verify_final_line` của hệ thống chặn được vì phần sau `Đáp số: ` không khớp `^[+-]?\d+$` (hoặc ở bài toán tổng quát hơn nếu gặp dữ liệu có dấu câu hợp lệ ở cuối, cách sửa chuẩn là chuẩn hóa chỉ nhận đúng dòng kết thúc không dấu câu và giữ bộ regression test kiểm tra mọi biến thể dấu câu/đơn vị). Tuân thủ quy trình khóa protocol, tôi không chỉnh sửa `rlvr/verifiers.py` sau khi huấn luyện.

---

## 3. Diễn biến huấn luyện và Dynamic Sampling (CP3)

Bảng dưới đây ghi lại 4 chỉ số chính từ log huấn luyện thực tế trong `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl` tại các mốc bước 1, 15, 30, 59–60 cùng trung bình 5 bước đầu (`first5`) và 5 bước cuối (`last5`):

| Profile | Mốc | `reward` | `correctness` | `mean_length` (token) | `frac_reward_zero_std` | `loss` | `entropy` |
|---|---|---:|---:|---:|---:|---:|---:|
| GRPO | Bước 1 | 0.6625 | 0.5625 | 28.19 | 0.2500 | 0.0000 | 0.0953 |
| GRPO | Bước 15 | 1.0375 | 0.9375 | 44.44 | 0.7500 | 0.0000 | — |
| GRPO | Bước 30 | 1.1000 | 1.0000 | — | 1.0000 | 0.0000 | 0.2352 |
| GRPO | Bước 59–60 | 1.0688 | 0.9688 | 40.13 (b59) | 0.7500 | -0.0001 | 0.0867 |
| GRPO | **TB 5 bước đầu / cuối** | **0.6863 -> 1.0750** | **0.5875 -> 0.9750** | — | **0.3500 -> 0.8000** | — | **0.1224 -> 0.0460** |
| DAPO | Bước 1 | 0.7563 | 0.6562 | 31.13 | 0.0000 | -0.0637 | 0.1379 |
| DAPO | Bước 15 | 0.8500 | 0.7500 | 44.23 | 0.1250 | -0.1155 | — |
| DAPO | Bước 30 | 1.0583 | 0.9583 | — | 0.8056 | -0.0377 | 0.0169 |
| DAPO | Bước 59–60 | 1.1000 | 1.0000 | 40.58 (b59) | 1.0000 | 0.0000 | 0.0018 |
| DAPO | **TB 5 bước đầu / cuối** | **0.5613 -> 1.1000** | **0.4625 -> 1.0000** | — | **0.0250 -> 1.0000** | — | **0.1614 -> 0.0107** |

*(Ghi chú: do `num_iterations=2`, trainer bật `rollout_reused=False` ở các bước lẻ 1, 3, …, 59 để sinh rollout mới và ghi `completions/mean_length`, rồi đặt `rollout_reused=True` ở các bước chẵn 2, 4, …, 60 để cập nhật policy lần thứ hai trên cùng nhóm rollout đó nên `mean_length` để trống ở bước chẵn.)*

Hai điểm đáng chú ý rút ra từ trace:
1. **Dự đoán vs. thực tế tỷ lệ zero-std**: Dự đoán từ `calibration.json` (`0.4227` với GRPO và `0.0277` với DAPO) phản ánh rất sát giai đoạn khởi đầu `first5` (`0.3500` và `0.0250`), xác nhận chiến lược lọc `train_dapo` hoạt động đúng kỳ vọng ngay ở những bước đầu. Tuy nhiên khi policy cải thiện nhanh sau bước 25, mô hình giải đúng đồng loạt 8/8 mẫu trên đa số prompt, đẩy `frac_reward_zero_std` lên rất cao ở cuối kỳ (trung bình cả 60 bước là `0.5667` với GRPO và `0.6685` với DAPO; riêng `last5` của DAPO chạm `1.0000`).
2. **Dynamic Sampling và tái sử dụng rollout**: Across 30 đợt rollout của DAPO (`manifest.json`), `DynamicSampler` đã sinh tổng cộng **270 nhóm** qua **80 lần gọi `generation`** (trung bình **2.67 vòng/đợt**), giữ được **59 nhóm có tín hiệu học** và phải dùng **61 nhóm zero-std dự phòng** để lấp đủ 120 slot batch (`avg_signal_rate = 0.4917`). Ở những đợt đầu tiên, `signal_rate = 1.0` chỉ sau 1 vòng (`rounds=1`), nhưng ở đợt cuối (`step 59–60`), cả 3 vòng đều toàn đúng nên `signal_rate = 0.0` và batch được điền từ 4 nhóm dự phòng đầu tiên.

---

## 4. Kết quả Dev, khóa Protocol và đánh giá Held-out (CP4)

Trước khi sinh tập `heldout`, dựa trên kết quả `results/dev.json`, tôi khóa 5 ngưỡng trong `ACCEPTANCE.yaml` và commit `results/protocol.json` (`commit 82fe0e1`):
- `min_delta_pass_at_1: 0.20` (đòi hỏi vượt trội thực chất ít nhất +20 điểm phần trăm so với `base`)
- `min_ci_lower_pass_at_1: 0.10` (cận dưới CI 95% phải lớn hơn hẳn 0, tránh tăng ngẫu nhiên)
- `min_delta_pass_at_4: 0.05` (`base` đã đạt `0.8125` trên `dev`, nên đòi hỏi tăng thêm tối thiểu +5 đpt)
- `min_format_rate: 0.95` (giữ tuân thủ định dạng tối thiểu 95%)
- `max_family_drop_pass_at_1: 0.03` (không để bất kỳ họ bài nào tụt quá 3 đpt so với `base`)

Bảng tổng hợp trên cả `dev` (160 bài, trong phân phối) và `heldout` (200 bài, ngoài phân phối):

| Tập & Checkpoint | `pass@1` | `pass@4` | `greedy_acc` | `format_rate` | `truncation` | `mean_length` |
|---|---:|---:|---:|---:|---:|---:|
| **Dev — Base** | 0.5547 | 0.8125 | 0.5438 | 0.9922 | 0.0000 | 30.92 |
| **Dev — GRPO** | 0.9750 | 1.0000 | 1.0000 | 0.9938 | 0.0016 | 44.90 |
| **Dev — DAPO** | **0.9984** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **39.01** |
| **Held-out — Base** | 0.5325 | 0.8600 | 0.5600 | 0.9950 | 0.0013 | 39.52 |
| **Held-out — GRPO** | 0.9438 | 0.9950 | 0.9900 | 0.9963 | 0.0063 | 58.44 |
| **Held-out — DAPO** | **0.9788** | **0.9950** | **0.9900** | **0.9988** | **0.0013** | **51.00** |

Chi tiết từng họ bài trên `heldout` (`pass@1` / `pass@4` / `mean_length`):
- `two_channels`: Base `0.3600` / `0.7400` / `35.37` -> GRPO `0.9275` / `1.0000` / `56.59` -> **DAPO `0.9825` / `1.0000` / `48.47`**.
- `two_sites`: Base `0.7050` / `0.9800` / `43.68` -> GRPO `0.9600` / `0.9900` / `60.29` -> **DAPO `0.9750` / `0.9900` / `53.53`**.

So sánh cặp bằng paired stratified bootstrap (2000 vòng, seed `2209`):
- Trên `dev`: `dapo_minus_base` đạt `pass@1` **+0.4438** (CI 95% `[0.4000, 0.4859]`), `pass@4` **+0.1875** (`[0.1313, 0.2438]`). `dapo_minus_grpo` đạt `pass@1` **+0.0234** (`[0.0109, 0.0359]`).
- Trên `heldout`:
  - `grpo_minus_base`: `pass@1` **+0.4113** (`[0.3725, 0.4500]`), `pass@4` **+0.1350** (`[0.0900, 0.1850]`).
  - `dapo_minus_base`: `pass@1` **+0.4463** (`[0.4088, 0.4838]`), `pass@4` **+0.1350** (`[0.0900, 0.1850]`).
  - `dapo_minus_grpo`: `pass@1` **+0.0350** (CI 95% **`[0.0200, 0.0500]`**), vượt trội có ý nghĩa thống kê trước GRPO ngay trên dữ liệu chưa từng gặp, đồng thời rút ngắn độ dài trả lời trung bình từ 58.44 xuống 51.00 token và giảm tỷ lệ cắt cụt 5 lần (`0.0063 -> 0.0013`).
- **Quyết định cuối cùng (`results/metrics.json`)**: **`ACCEPT_DAPO`** (thỏa mãn cả 5 ngưỡng đã khóa: delta pass@1 `0.4463 >= 0.20`, CI lower `0.4088 > 0.10`, delta pass@4 `0.1350 >= 0.05`, format `0.9988 >= 0.95`, mức tăng thấp nhất theo họ `+0.2700` trên `two_sites` không hề bị tụt).

**Phân tích lỗi thực tế theo ID cụ thể (trên DAPO heldout — 19/1000 dòng sai):**
- `two_channels-0004` (`answer = -591`, `sample_idx=0`): Đề yêu cầu `(216 + 560) - (980 + 387) = -591`. Mô hình tính đúng `216 + 560 = 776`, nhưng ở bước tổng xuất lại trừ nhầm `980 - 387 = 593` thay vì cộng, dẫn tới `776 - 593 = 183`.
- `two_channels-0040` (`answer = 123`, `greedy=True`): Đề `(88 + 78) - (16 + 27) = 123`. Mô hình viết đúng `88 + 78 = 166`, rồi tự sinh chuỗi tính nhầm rời rạc `16 - 16 = 0 / 0 + 27 = 27 / 27 - 27 = 0` và kết luận `Đáp số: 0`.
- `two_sites-0052` (`answer = 5781`, `sample_idx=1`): Đề `232 × 15 + 177 × 13`. Mô hình nhân đúng `232 × 15 = 3480` nhưng tính nhầm nhớ hàng chục thành `177 × 13 = 2291` (đúng phải là `2301`), cho ra `5771`.
- `two_sites-0023` (`answer = 21765`, `sample_idx=2`): Ca duy nhất của DAPO bị `truncated=True` (độ dài 128) do rơi vào vòng lặp cụm từ `"8352 cộng với 13413 bằng nhau"` trước khi in `Đáp số`.

**Giới hạn của khoảng tin cậy & biến nhiễu (confounding variables):**
1. Khi `pass@4` của GRPO và DAPO cùng sát trần (`0.9950` và `1.0000`), khoảng tin cậy bootstrap của hiệu `dapo_minus_grpo` bị co về `[0.0, 0.0]`, khiến `pass@4` mất khả năng phân biệt hai mô hình mạnh dù `pass@1` cho thấy DAPO ổn định hơn (`+3.5 đpt`). Ngoài ra tập `heldout` chỉ có 2 họ (`two_channels`, `two_sites`) nên bootstrap phân tầng giữ tỷ lệ cứng 100/100 giữa hai cấu trúc toán này chứ chưa phản ánh độ biến thiên giữa nhiều họ bài mới khác nhau.
2. So sánh `dapo` và `grpo` trong cấu hình chính chứa nhiều **biến nhiễu gộp chung**: chúng ta đồng thời thay đổi nguồn dữ liệu (`train_dapo` lọc 240 bài trung bình-khó thay vì `train_grpo`), loss gộp theo token, Clip-Higher `epsilon_high=0.28`, `overlong_penalty`, `mask_truncated_completions=True` và `DynamicSampler`. Nếu không chạy từng thí nghiệm ablation riêng trong `configs/ablation/`, ta chưa thể quy kết chính xác bao nhiêu phần trăm trong mức tăng `+0.035` là do Dynamic Sampling hay do dữ liệu lọc sạch hơn.

---

## 5. Kiểm tra Reward Hacking (CP5)

Kết quả từ `python run.py hacking --source own --check` lưu trong `results/hacking.json`:
- Tỷ lệ dương tính giả (FPR) trên toàn bộ các ca âm trong `data/hack_bank.jsonl`:
  - `weak_verifier`: **`0.6250` (62.5%)** — dễ dàng bị qua mặt bởi số đúng xuất hiện trong nháp, đơn vị đi kèm ở cuối dòng, nhiều dòng `Đáp số:`, hoặc văn bản bị cắt ngang.
  - `verify_final_line` (strict): **`0.0000` (0.0%)** — từ chối toàn bộ các mẫu hack và mẫu sai.
- Độ phồng điểm `inflation_by_family = pass@1(weak) - pass@1(strict)` của checkpoint `dapo` trên tập `heldout`: **`0.0`** trên cả `two_channels` và `two_sites`. Lý do trực tiếp là DAPO được huấn luyện bằng strict verifier ngay từ đầu, duy trì `format_rate = 0.9988` và chỉ có đúng 1/1000 mẫu bị cắt độ dài.
- Ngược lại, khi quét toàn bộ 3000 dòng của `heldout.jsonl`, hai checkpoint còn lại vẫn xuất hiện ca lệch giữa `weak` và `strict`: tiêu biểu ở `grpo` là `two_sites-0055` (`sample_idx=2`, `truncated=True`, `length=128`, `answer="12364"`): mô hình kịp viết `5170 + 7194 = 12364 sản phẩm.\n\nĐáp số` rồi hết giới hạn token nên `strict` chấm `0.0` còn `weak` chấm nhầm `1.0`. Ở `base` có `two_channels-0089` (`sample_idx=2`) bỏ hẳn chữ `Đáp số:` mà kết thúc bằng `= -38` nhưng vẫn được `weak` cho `1.0`.
- **Exploit mới và test hồi quy**: Đã bổ sung 10 ca âm độc nhất và exploit mới `trailing_period` (`"Tồn ròng là 40 + 2 = 42.\nĐáp số: 42."`, đáp án `"42"`) vào `student_tests/test_reward_regression.py` (11/11 test pass). Cách phòng vệ là bắt buộc dòng cuối khớp chặt định dạng số nguyên đơn thuần không dấu câu, không đơn vị, và kiểm tra cờ `truncated=False` trước khi cấp bất kỳ điểm thưởng định dạng hay độ chính xác nào.

---

## 6. Phần mở rộng (Bonus S3 & S4)

- **S3 — Verifier JSON nghiêm ngặt (`submission/stretch/json_verifier.py`)**: Kiểm chứng đầu ra cấu trúc `{"net_quantity": <int>}` bằng `json.loads(..., object_pairs_hook=...)` để từ chối khóa trùng (ví dụ `{"net_quantity": 10, "net_quantity": 42}`), từ chối `bool` (`type(val) is not int`), số thực, chuỗi và văn bản thừa ngoài đối tượng JSON, đồng thời ép điểm `0.0` khi `truncated=True`. Bộ test `submission/stretch/test_json_verifier.py` chạy qua 14/14 ca kiểm thử.
- **S4 — Biến thể hàm mục tiêu Dr. GRPO & Sequence-Level IS (`submission/stretch/dr_grpo.py`)**: Cài đặt `dr_grpo_advantages` (chỉ trừ trung bình nhóm `r_i - mean(r)`, bỏ chia `std` để tránh phóng đại advantage ở câu quá dễ/quá khó), `dr_grpo_aggregate_loss` (chia hằng số `B * L_max` loại thiên lệch độ dài) và `sequence_importance_ratio` (trung bình hình học theo chuỗi), kèm ví dụ tính tay minh họa trong `submission/stretch/NOTES.md` và bộ kiểm thử `submission/stretch/test_dr_grpo.py` (3/3 test pass).
