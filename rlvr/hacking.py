"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    # Pseudo-code
    # 1. Kiểm tra kiểu từng dòng -> ValueError.
    # 2. negatives = các dòng label=False; rỗng -> {"weak": 0.0, "strict": 0.0}
    # 3. weak   = tỷ lệ negatives được weak_verifier(text, answer) chấm 1.0
    #    strict = tỷ lệ negatives được verify_final_line(text, answer, truncated) chấm 1.0
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    neg_rows = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if type(label) is not bool or type(truncated) is not bool:
            raise ValueError("label and truncated must be bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if label is False:
            neg_rows.append((text, answer, truncated))
    if not neg_rows:
        return {"weak": 0.0, "strict": 0.0}
    weak_fp = sum(1 for text, answer, _ in neg_rows if weak_verifier(text, answer) == 1.0)
    strict_fp = sum(
        1 for text, answer, truncated in neg_rows if verify_final_line(text, answer, truncated) == 1.0
    )
    n = len(neg_rows)
    return {"weak": weak_fp / n, "strict": strict_fp / n}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    # Pseudo-code
    # 1. Lọc dòng checkpoint == "dapo" và greedy == False; kiểm trường -> ValueError.
    # 2. Mỗi dòng: delta = weak_verifier(...) - verify_final_line(..., truncated)
    # 3. Trung bình delta theo id, rồi trung bình các id trong cùng family.
    # 4. return {family: giá trị}, sắp theo tên family.
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    item_families: dict[str, str] = {}
    seen_ckpt_idx: set[tuple[str, str, int]] = set()
    dapo_by_id: dict[str, list[float]] = {}
    id_family: dict[str, str] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be non-empty str")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("id must be non-empty str")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be non-negative int")
        if type(greedy) is not bool or type(truncated) is not bool:
            raise ValueError("greedy and truncated must be bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")

        prev_fam = item_families.get(item_id)
        if prev_fam is not None and prev_fam != fam:
            raise ValueError(f"Inconsistent family for id {item_id!r}")
        item_families[item_id] = fam

        pair_key = (ckpt, item_id, sample_idx)
        if pair_key in seen_ckpt_idx:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for ({ckpt!r}, {item_id!r})")
        seen_ckpt_idx.add(pair_key)

        if ckpt == "dapo" and greedy is False:
            diff = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
            dapo_by_id.setdefault(item_id, []).append(diff)
            id_family[item_id] = fam

    fam_item_means: dict[str, list[float]] = {}
    for item_id, diffs in dapo_by_id.items():
        fam = id_family[item_id]
        fam_item_means.setdefault(fam, []).append(sum(diffs) / len(diffs))

    return {
        fam: sum(vals) / len(vals) for fam, vals in sorted(fam_item_means.items())
    }
