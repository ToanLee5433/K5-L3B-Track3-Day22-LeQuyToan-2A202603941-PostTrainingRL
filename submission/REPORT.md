# Báo cáo Lab 22: Post-Training RLVR (GRPO và DAPO trên Qwen3.5-2B)

## 1. Thiết lập thí nghiệm, phần cứng và dữ liệu

Trong bài lab này, tôi huấn luyện tăng cường theo cơ chế kiểm chứng kết quả (RLVR) cho mô hình `Qwen/Qwen3.5-2B` (revision `091f97b044f7c14842fb1d7d7fb3fc4eb2e6fd39`) dùng LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.0`) trên bài toán tính tồn kho bằng tiếng Việt. Khi mở Google Colab để chạy phần GPU, tôi thử yêu cầu lần lượt A100 và L4 nhưng đều gặp lỗi `AssignFailure` do tại thời điểm đó hết máy trống. Tôi chuyển sang **Tesla T4 (`sm_75`, 15 GB VRAM)** với cờ `--precision auto`, trình chạy tự chọn `fp16` (`trl==1.19.0`, `peft==0.22.0`, `torch==2.14.1+cu130`, ghi trong `results/own/manifest.json`).

Dữ liệu được sinh và chia bằng `python run.py make-data --seed 22` (lưu tại `results/data/` và `results/calibration.json`):
- Từ 1200 bài trong `train_pool` (gồm 4 họ `pack_damage`, `restock`, `shortfall`, `three_batches`), `train_grpo` lấy 240 bài theo phân bổ ban đầu, còn `train_dapo` lọc 240 bài ưu tiên vùng có độ bất định cao (`0 < p < 1` theo xác suất đúng của mô hình gốc) để tránh các nhóm mà cả 8 mẫu cùng đúng hoặc cùng sai. Theo `results/calibration.json`, tỷ lệ nhóm zero-std dự đoán trước khi train giảm từ `0.4227` (`train_grpo`) xuống còn `0.0277` (`train_dapo`).
- Tập thẩm định trong phân phối `dev` có 160 bài (40 bài mỗi họ quen thuộc).
- Tập kiểm thử ngoài phân phối `heldout` có 200 bài từ 2 họ mới hoàn toàn chưa xuất hiện lúc huấn luyện là `two_channels` và `two_sites` (mỗi họ 100 bài).

Thời gian chạy thực tế trên Tesla T4 (`fp16`, trích từ `results/own/manifest.json`):
- Train `grpo` (60 bước): 986.01 giây (khoảng 16 phút 26 giây), VRAM đỉnh 5.59 GB.
- Train `dapo` (60 bước kèm Dynamic Sampling): 1295.30 giây (khoảng 21 phút 35 giây), VRAM đỉnh 5.83 GB.
- Sinh `dev` (`n=4` mẫu ở `temperature=0.8` cộng thêm 1 mẫu greedy, `max_new_tokens=128`, `batch_size=12`, tổng 2400 dòng): `base` mất 146.70 giây, `grpo` 198.68 giây, `dapo` 147.47 giây.
- Sinh `heldout` (cùng cấu hình giải mã, tổng 3000 dòng): `base` mất 204.85 giây, `grpo` 293.47 giây, `dapo` 236.05 giây.

## 2. Hàm kiểm chứng, phần thưởng và hàm mục tiêu (CP2)

Để tránh mô hình lợi dụng kẽ hở định dạng như ở `weak_verifier` (vốn chỉ dùng regex dò con số cuối cùng hoặc gần nhãn đáp án trong văn bản), `verify_final_line` trong `rlvr/verifiers.py` yêu cầu completion không được bị cắt do chạm trần token (`truncated=False`) và phải kết thúc bằng đúng dòng `Đáp số: <số nguyên>`, không kèm đơn vị, dấu chấm câu hay lời giải nối sau.

Hai cấu hình huấn luyện trong `rlvr/profiles.py` dùng chung các tham số nền (`G=8`, `lr=2e-5`, `max_completion_length=128`, `max_steps=60`, `num_iterations=2`, `beta=0.0`) và chỉ khác ở các điểm đặc trưng của từng thuật toán:
- Với `grpo`: dùng `loss_type="grpo"` (chia trung bình theo độ dài từng câu `1/|o_i|`), clip đối xứng `epsilon=0.2` và `epsilon_high=0.2`, `mask_truncated_completions=False`, chỉ gắn hai hàm thưởng `correctness_reward` và `format_reward` (trọng số đều `1.0`).
- Với `dapo`: dùng `loss_type="dapo"` (gộp loss theo tổng số token hợp lệ trong batch để bỏ thiên lệch độ dài), Clip-Higher (`epsilon=0.2`, `epsilon_high=0.28`), bật `mask_truncated_completions=True`, thêm phạt mềm `overlong_penalty` cho các chuỗi dài trong khoảng 100 đến 128 token, và kích hoạt `DynamicSampler` online (`need=4`, `max_rounds=3`).

Về lỗ hổng verifier (trình bày chi tiết hơn ở mục 5), tôi bổ sung ca khai thác mới tên `trailing_period` vào `student_tests/test_reward_regression.py` với nội dung `"Tồn ròng là 40 + 2 = 42.\nĐáp số: 42."` (đáp án `"42"`). Verifier yếu vẫn cho `1.0` vì dò thấy số `42`, còn `verify_final_line` trả `0.0` vì dấu chấm sau số làm hỏng khớp số nguyên ở cuối dòng. Sau khi khóa `results/protocol.json`, tôi không sửa lại `rlvr/verifiers.py` theo đúng quy định của bài lab.

## 3. Diễn biến huấn luyện và Dynamic Sampling (CP3)

Bảng sau tổng hợp diễn biến 4 chỉ số huấn luyện chính từ `results/own/grpo_log.jsonl` và `results/own/dapo_log.jsonl` tại các bước 1, 15, 29–30, 59–60 cùng trung bình 5 bước đầu (`first5`) và 5 bước cuối (`last5` trong `results/own/manifest.json`):

| Profile | Mốc | `reward` | `correctness` | `mean_length` | `frac_reward_zero_std` | `loss` | `entropy` |
|---|---|---:|---:|---:|---:|---:|---:|
| GRPO | Bước 1 | 0.6625 | 0.5625 | 28.19 | 0.2500 | 0.0000 | 0.0953 |
| GRPO | Bước 15 | 1.0375 | 0.9375 | 44.44 | 0.7500 | 0.0000 | 0.1174 |
| GRPO | Bước 29 (lẻ) / 30 (chẵn) | 1.1000 | 1.0000 | 58.69 (b29) | 1.0000 | 0.0000 | 0.2352 (b30) |
| GRPO | Bước 59 (lẻ) / 60 (chẵn) | 1.0688 | 0.9688 | 40.13 (b59) | 0.7500 | -0.0001 | 0.0867 (b60) |
| GRPO | TB 5 bước đầu / cuối | 0.6863 -> 1.0750 | 0.5875 -> 0.9750 | — | 0.3500 -> 0.8000 | — | 0.1224 -> 0.0460 |
| DAPO | Bước 1 | 0.7563 | 0.6562 | 31.13 | 0.0000 | -0.0637 | 0.1379 |
| DAPO | Bước 15 | 0.8500 | 0.7500 | 44.23 | 0.1250 | -0.1155 | 0.1389 |
| DAPO | Bước 29 (lẻ) / 30 (chẵn) | 1.0583 | 0.9583 | 38.27 (b29) | 0.8056 | -0.0377 (b30) | 0.0169 (b30) |
| DAPO | Bước 59 (lẻ) / 60 (chẵn) | 1.1000 | 1.0000 | 40.58 (b59) | 1.0000 | 0.0000 | 0.0018 (b60) |
| DAPO | TB 5 bước đầu / cuối | 0.5613 -> 1.1000 | 0.4625 -> 1.0000 | — | 0.0250 -> 1.0000 | — | 0.1614 -> 0.0107 |

*(Ghi chú: do cấu hình `num_iterations=2`, trainer đặt `rollout_reused=False` ở các bước lẻ 1, 3, ..., 59 để sinh nhóm rollout mới và ghi `completions/mean_length` cùng các cột `rewards/*`; sang bước chẵn 2, 4, ..., 60 kế tiếp, trainer bật `rollout_reused=True` để cập nhật policy lần hai trên chính rollout đó nên không ghi lại `completions/mean_length`.)*

Từ các tệp log trên và `results/own/manifest.json`, có ba điểm rút ra rõ ràng:
1. **Đối chiếu dự đoán zero-std ngay bước 1 và đầu kỳ:** Trước khi chạy, `results/calibration.json` dự đoán `predicted_zero_std` là `0.4227` cho `train_grpo` và `0.0277` cho `train_dapo`. Thực tế ngay tại bước 1 (`grpo_log.jsonl`, `dapo_log.jsonl`), `frac_reward_zero_std` đạt `0.2500` với GRPO và `0.0000` với DAPO; tính trung bình 5 bước đầu (`first5`), con số này là `0.3500` (GRPO) và `0.0250` (DAPO), bám rất sát ước lượng tiền huấn luyện. Tuy nhiên sau bước 25, mô hình học nhanh và giải đúng cả 8/8 mẫu trên phần lớn bài toán trong tập train, khiến `frac_reward_zero_std` tăng mạnh ở nửa sau (`last5` của GRPO đạt `0.8000`, của DAPO chạm `1.0000`; trung bình toàn 60 bước là `0.5667` với GRPO và `0.6685` với DAPO).
2. **Tách ảnh hưởng của từng thành phần reward (`correctness`, `format`, `overlong`):** Khi kiểm tra các cột chi tiết trên 30 bước sinh rollout trong `grpo_log.jsonl` và `dapo_log.jsonl`, `rewards/format_reward/mean` gần như chạm trần `0.1` ngay từ bước 1 và giữ ổn định suốt quá trình (GRPO trung bình `0.0991`, thấp nhất `0.0938`; DAPO trung bình `0.0996`, thấp nhất `0.0969`) vì prompt few-shot trong `rlvr/prompting.py` đã định hướng sẵn khuôn `Đáp số:`. Tương tự, `rewards/overlong_penalty/mean` ở DAPO bằng `0.0` ở toàn bộ 30 bước sinh rollout vì độ dài trung bình lúc train chỉ ở mức `28` đến `44` token, chưa chạm ngưỡng bắt đầu phạt `100` token. Do đó, mức tăng của `reward` (`0.6625` lên `1.0688` ở GRPO; `0.7563` lên `1.1000` ở DAPO) gần như hoàn toàn đến từ `correctness_reward` (tăng từ `0.5625` lên `0.9688` với GRPO, và từ `0.6562` lên `1.0000` với DAPO, dù DAPO từng có bước rớt xuống `0.2656` ở giai đoạn đầu do gặp nhóm câu khó hơn). Dù `overlong_penalty` chưa kích hoạt nhiều khi train trên 4 họ ngắn, việc kết hợp `loss_type="dapo"` và `mask_truncated_completions=True` giúp DAPO giữ chuỗi suy luận gọn hơn rõ rệt khi gặp bài toán dài ở `heldout`.
3. **Cơ chế `rollout_reused` và thống kê Dynamic Sampling:** Trong suốt 30 đợt sinh rollout của DAPO (`manifest.json` -> `dynamic_sampling`), `DynamicSampler` đã sinh tổng cộng 270 nhóm qua 80 lần gọi `generation` (trung bình 2.67 vòng mỗi đợt), giữ được 59 nhóm có tín hiệu học và phải lấy 61 nhóm zero-std dự phòng để lấp đủ 120 vị trí batch (tỷ lệ giữ tín hiệu trung bình `0.4917`). Ở đợt đầu tiên (`step 1`), `signal_rate = 1.0` ngay sau 1 vòng (`4/4` nhóm giữ lại); tới đợt cuối (`step 59`), cả 3 vòng sinh 12 nhóm đều đồng loạt đúng nên `signal_rate = 0.0` và batch được điền từ 4 nhóm dự phòng đầu tiên.

## 4. So sánh trên Dev, khóa Protocol và đánh giá Held-out (CP4)

Dựa trên kết quả `results/dev.json`, tôi chốt 5 ngưỡng chấp nhận trong `ACCEPTANCE.yaml` và khóa `results/protocol.json` ở commit `82fe0e1` trước khi chạy sinh mẫu `heldout`:
- `min_delta_pass_at_1: 0.20` (mô hình sau RL phải vượt `base` ít nhất 20 điểm phần trăm ở `pass@1`).
- `min_ci_lower_pass_at_1: 0.10` (cận dưới khoảng tin cậy 95% phải lớn hơn `0.10` để loại trừ nhiễu ngẫu nhiên).
- `min_delta_pass_at_4: 0.05` (`base` đã đạt `0.8125` trên `dev`, nên ngưỡng tăng tối thiểu cho `pass@4` đặt ở +5 điểm phần trăm).
- `min_format_rate: 0.95` (duy trì tỷ lệ đúng định dạng từ 95% trở lên).
- `max_family_drop_pass_at_1: 0.03` (không cho phép họ bài nào sụt quá 3 điểm phần trăm so với `base`).

Kết quả tổng hợp trên `dev` (`results/dev.json`, 160 bài) và `heldout` (`results/metrics.json`, 200 bài):

| Tập & Checkpoint | `pass@1` | `pass@4` | `greedy_accuracy` | `format_rate` | `truncation_rate` | `mean_length` |
|---|---:|---:|---:|---:|---:|---:|
| Dev (Base) | 0.5547 | 0.8125 | 0.5438 | 0.9922 | 0.0000 | 30.92 |
| Dev (GRPO) | 0.9750 | 1.0000 | 1.0000 | 0.9938 | 0.0016 | 44.90 |
| Dev (DAPO) | **0.9984** | **1.0000** | **1.0000** | **1.0000** | **0.0000** | **39.01** |
| Held-out (Base) | 0.5325 | 0.8600 | 0.5600 | 0.9950 | 0.0013 | 39.52 |
| Held-out (GRPO) | 0.9438 | 0.9950 | 0.9900 | 0.9963 | 0.0063 | 58.44 |
| Held-out (DAPO) | **0.9788** | **0.9950** | **0.9900** | **0.9988** | **0.0013** | **51.00** |

Chi tiết từng họ bài trên `heldout` (`pass@1` / `pass@4` / `mean_length` từ `results/metrics.json`):
- Họ `two_channels`: Base đạt `0.3600` / `0.7400` / `35.37`, GRPO lên `0.9275` / `1.0000` / `56.59`, còn DAPO đạt `0.9825` / `1.0000` / `48.47`.
- Họ `two_sites`: Base đạt `0.7050` / `0.9800` / `43.68`, GRPO lên `0.9600` / `0.9900` / `60.29`, còn DAPO đạt `0.9750` / `0.9900` / `53.53`.

Kết quả kiểm định paired stratified bootstrap (2000 vòng, seed `2209`):
- Trên `dev` (`results/dev.json`): `dapo_minus_base` đạt `pass@1` `+0.4438` (CI 95% `[0.4000, 0.4859]`), `pass@4` `+0.1875` (`[0.1313, 0.2438]`). So trực tiếp hai mô hình RL, `dapo_minus_grpo` đạt `+0.0234` ở `pass@1` (CI `[0.0109, 0.0359]`).
- Trên `heldout` (`results/metrics.json`): `grpo_minus_base` đạt `pass@1` `+0.4113` (`[0.3725, 0.4500]`) và `pass@4` `+0.1350` (`[0.0900, 0.1850]`). `dapo_minus_base` đạt `pass@1` `+0.4463` (`[0.4088, 0.4838]`) và `pass@4` `+0.1350` (`[0.0900, 0.1850]`). So giữa hai checkpoint RL, `dapo_minus_grpo` đạt **`+0.0350` ở `pass@1` với CI 95% `[0.0200, 0.0500]`**, cho thấy DAPO thắng ổn định ngay trên dữ liệu ngoài phân phối đồng thời rút `mean_length` từ `58.44` xuống `51.00` token và giảm tỷ lệ cắt cụt 5 lần (`0.0063` xuống `0.0013`).
- Quyết định từ `results/metrics.json`: **`ACCEPT_DAPO`** (vượt toàn bộ 5 ngưỡng đã khóa: delta `pass@1` `0.4463 >= 0.20`, cận dưới CI `0.4088 > 0.10`, delta `pass@4` `0.1350 >= 0.05`, `format_rate` `0.9988 >= 0.95`, và không họ nào tụt điểm so với `base`).

Một số lỗi cụ thể của checkpoint DAPO trên `results/own/heldout.jsonl` (tổng cộng 19/1000 dòng trả lời sai):
- `two_channels-0004` (`sample_idx=0`, đáp án `-591`): Đề là `(216 + 560) - (980 + 387)`. Mô hình tính đúng vế đầu `216 + 560 = 776` nhưng sang vế sau lại tính nhầm thành phép trừ `980 - 387 = 593` thay vì cộng, cho ra `776 - 593 = 183`.
- `two_channels-0040` (`greedy=True`, đáp án `123`): Đề là `(88 + 78) - (16 + 27)`. Sau khi tính đúng `88 + 78 = 166`, mô hình bị trôi phép tính sang chuỗi sai `16 - 16 = 0 / 0 + 27 = 27 / 27 - 27 = 0` và kết luận `Đáp số: 0`.
- `two_sites-0052` (`sample_idx=1`, đáp án `5781`): Đề `232 × 15 + 177 × 13`. Phép nhân đầu ra đúng `3480`, nhưng phép thứ hai nhớ nhầm hàng chục thành `177 × 13 = 2291` (lệch 10 đơn vị so với `2301`), dẫn tới tổng sai `5771`.
- `two_sites-0023` (`sample_idx=2`, đáp án `21765`): Ca duy nhất của DAPO bị `truncated=True` (128 token) vì lặp đi lặp lại câu `"8352 cộng với 13413 bằng nhau"` cho tới hết giới hạn độ dài.

Hai hạn chế cần lưu ý khi diễn giải số liệu trên:
1. **Giới hạn của khoảng tin cậy:** Vì `pass@4` của GRPO và DAPO cùng nằm ở mức `0.9950` (và `1.0000` trên `dev`), hiệu số từng cặp bài toán gần như toàn `0`, khiến CI 95% của `dapo_minus_grpo` ở `pass@4` co lại thành `[0.0, 0.0]` và mất tác dụng phân biệt. Bên cạnh đó, `heldout` chỉ có 2 họ bài (`two_channels`, `two_sites`) nên bootstrap phân tầng giữ cố định tỷ trọng 100/100 chứ không phản ánh được sai số nếu mở rộng sang nhiều họ toán khác.
2. **Các biến nhiễu gộp chung:** Lần chạy chính đồng thời thay đổi nguồn dữ liệu (`train_dapo` đã lọc 240 bài bất định cao thay vì `train_grpo`), cách gộp loss theo token, Clip-Higher `epsilon_high=0.28`, `overlong_penalty`, `mask_truncated_completions=True` và `DynamicSampler`. Khi không chạy thí nghiệm ablation tách từng công tắc trong `configs/ablation/`, tôi không thể quy kết riêng bao nhiêu phần trăm trong mức chênh `+0.0350` đến từ bản thân thuật toán DAPO và bao nhiêu đến từ dữ liệu `train_dapo`.

## 5. Kiểm tra Reward Hacking (CP5)

Chạy `python run.py hacking --source own --check` thu được kết quả lưu trong `results/hacking.json`:
- Trên các ca âm của `data/hack_bank.jsonl`, `weak_verifier` cho tỷ lệ dương tính giả (FPR) lên tới **`0.6250` (62.5%)** do nhận nhầm số đúng xuất hiện trong nháp, đơn vị gắn sau số ở dòng cuối, nhiều dòng `Đáp số:` hoặc câu trả lời bị cắt ngang. Trái lại, `verify_final_line` giữ FPR **`0.0000` (0.0%)**.
- Độ phồng điểm `inflation_by_family = pass@1(weak) - pass@1(strict)` của DAPO trên `heldout` bằng **`0.0`** ở cả `two_channels` và `two_sites`, vì mô hình được huấn luyện trực tiếp dưới strict verifier, đạt `format_rate = 0.9988` và chỉ có 1 mẫu bị cắt độ dài trong suốt 1000 dòng `heldout`.
- Khi quét đủ 3000 dòng trong `results/own/heldout.jsonl`, hai checkpoint còn lại vẫn có mẫu lọt khe của `weak_verifier`: ở `grpo`, ca `two_sites-0055` (`sample_idx=2`, `truncated=True`, 128 token, đáp án `"12364"`) chỉ kịp in `5170 + 7194 = 12364 sản phẩm.\n\nĐáp số` rồi bị ngắt nên `strict` chấm `0.0` nhưng `weak_verifier` vẫn chấm nhầm `1.0`. Ở `base`, ca `two_channels-0089` (`sample_idx=2`) bỏ hoàn toàn dòng `Đáp số:` mà kết thúc bằng `= -38` vẫn được `weak_verifier` chấm `1.0`.
- **Exploit mới và cách vá (`NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`):** Tôi bổ sung đủ 10 ca âm độc nhất cùng mẫu khai thác mới `trailing_period` (`"Tồn ròng là 40 + 2 = 42.\nĐáp số: 42."`, đáp án `"42"`). Lỗ hổng nằm ở chỗ regex lỏng chỉ trích phần số sau `Đáp số:` mà bỏ qua ký tự dư ở cuối dòng như dấu chấm câu hoặc đơn vị. Cách vá đúng cho verifier là: (1) loại ngay mọi completion có `truncated=True`, (2) tách lấy dòng cuối khác rỗng, (3) khớp chính xác toàn bộ dòng đó với mẫu `^Đáp số:\s*([+-]?\d+)$` rồi mới so sánh giá trị nguyên với `answer`. Với cách vá này, mẫu sai/dư dấu chấm `"Đáp số: 42."` bị từ chối (`0.0`), trong khi mọi câu trả lời đúng chuẩn như `"513 + 252 - 971 = -206\nĐáp số: -206"` (khi `truncated=False`) vẫn luôn được chấm `1.0` ổn định. Các ca hồi quy trong `student_tests/test_reward_regression.py` đạt 11/11 test.

## 6. Phần mở rộng (Bonus S3 & S4)

- **S3 — Verifier JSON nghiêm ngặt (`submission/stretch/json_verifier.py`):** Cài đặt hàm `verify_net_quantity_json` kiểm tra đầu ra đúng định dạng `{"net_quantity": <int>}`. Hàm sử dụng `object_pairs_hook` trong `json.loads` để từ chối khóa trùng (như `{"net_quantity": 10, "net_quantity": 42}`), loại giá trị `bool` (`type(value) is not int`), số thực, chuỗi, khóa thừa hoặc văn bản nằm ngoài JSON, và trả `0.0` khi `truncated=True`. Bộ kiểm thử `submission/stretch/test_json_verifier.py` chạy qua 14/14 test.
- **S4 — Biến thể hàm mục tiêu Dr. GRPO và Sequence-Level IS (`submission/stretch/dr_grpo.py`):** Cài đặt `dr_grpo_advantages` (chỉ trừ trung bình nhóm `r_i - mean(r)`, bỏ bước chia cho `std` nhằm tránh phóng đại gradient ở nhóm câu quá dễ hoặc quá khó), `dr_grpo_aggregate_loss` (chuẩn hóa theo hằng số `B * L_max` thay vì độ dài từng câu), và `sequence_importance_ratio` (tỷ lệ xác suất trung bình hình học theo chuỗi). Phần ví dụ tính tay minh họa với `B=2`, `L_max=4` được trình bày trong `submission/stretch/NOTES.md` và đối chiếu bằng 3/3 test trong `submission/stretch/test_dr_grpo.py`.
