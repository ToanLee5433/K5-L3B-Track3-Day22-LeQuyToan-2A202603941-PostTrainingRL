# Bonus S3 & S4 — Stretch Notes

## S3: Verifier JSON nghiêm ngặt cho bài toán tồn kho (`net_quantity`)
- Tệp: `submission/stretch/json_verifier.py`, bộ test: `submission/stretch/test_json_verifier.py`.
- Thiết kế từ chối khóa trùng qua `object_pairs_hook`, từ chối `bool` (`type(value) is not int`), số thực/chuỗi/lời giải thừa ngoài đối tượng JSON `{ "net_quantity": <int> }`, và đặt điểm `0.0` khi `truncated=True`.

## S4: Biến thể hàm mục tiêu — Dr. GRPO và Sequence-Level Importance Sampling
- Tệp: `submission/stretch/dr_grpo.py`, bộ test: `submission/stretch/test_dr_grpo.py`.
- **Ví dụ tính tay (B = 2, L_max = 4):**
  - Chuỗi 1 dài 2 token hợp lệ (`mask=[1,1,0,0]`): `token_losses = [4.0, 4.0, 0.0, 0.0]` -> tổng `8.0`, trung bình theo chuỗi `4.0`.
  - Chuỗi 2 dài 4 token hợp lệ (`mask=[1,1,1,1]`): `token_losses = [1.0, 1.0, 1.0, 1.0]` -> tổng `4.0`, trung bình theo chuỗi `1.0`.
  - **GRPO** (`1/B * sum (1/|o_i| * sum l_t)`): `(4.0 + 1.0) / 2 = 2.5` (mỗi token ở chuỗi ngắn bị gán trọng số `1/4`, chuỗi dài `1/8`).
  - **DAPO** (`sum l_t / sum |o_i|`): `(8.0 + 4.0) / (2 + 4) = 12 / 6 = 2.0` (đồng đều theo token `1/6`, nhưng tổng mẫu số thay đổi theo độ dài nhóm).
  - **Dr. GRPO** (`sum l_t / (B * L_max)`): `(8.0 + 4.0) / (2 * 4) = 12 / 8 = 1.5` (giữ đồng thời chuẩn hóa cố định theo ngân sách token và advantage `r_i - mean(r)` không chia `std`, loại cả thiên lệch độ dài lẫn thiên lệch độ khó).
