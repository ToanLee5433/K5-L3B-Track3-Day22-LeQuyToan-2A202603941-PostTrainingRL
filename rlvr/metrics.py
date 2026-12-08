"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    # Pseudo-code
    # 1. Kiểm tra miền -> ValueError.
    # 2. Nếu n - c < k: return 1.0
    # 3. return 1 - C(n - c, k) / C(n, k)      (math.comb)
    if type(n) is not int or type(c) is not int or type(k) is not int:
        raise ValueError("n, c, k must be ints (not bool)")
    if n < 1 or not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Invalid domain for n, c, k")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    # Pseudo-code
    # 1. Kiểm tra ba dict cùng tập id, iters, seed -> ValueError.
    # 2. delta[id] = a[id] - b[id]; gom delta theo family (family và id đều sắp tăng).
    # 3. rng = random.Random(seed)
    # 4. Lặp iters vòng: trong mỗi family có m id, rút m lần rng.randrange(m)
    #    (có hoàn lại); trung bình mọi delta đã rút -> một giá trị của vòng.
    # 5. Sắp các giá trị vòng; lo, hi = phần tử thứ ceil(p * iters) - 1, p = 0.025 và 0.975.
    # 6. return (trung bình delta gốc, lo, hi)
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict) or not a:
        raise ValueError("a, b, families must be non-empty dicts")
    if set(a.keys()) != set(b.keys()) or set(families.keys()) != set(a.keys()):
        raise ValueError("a, b, families must have identical keys")
    if type(iters) is not int or iters <= 0:
        raise ValueError("iters must be a positive int")
    if type(seed) is not int:
        raise ValueError("seed must be an int (not bool)")

    by_family: dict[str, list[str]] = {}
    deltas: dict[str, float] = {}
    for k in sorted(a.keys()):
        if not isinstance(k, str) or not k:
            raise ValueError("keys must be non-empty strs")
        va = a[k]
        vb = b[k]
        fam = families[k]
        if isinstance(va, bool) or not isinstance(va, (int, float)) or not math.isfinite(va):
            raise ValueError("a values must be finite numbers (not bool)")
        if isinstance(vb, bool) or not isinstance(vb, (int, float)) or not math.isfinite(vb):
            raise ValueError("b values must be finite numbers (not bool)")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family names must be non-empty strs")
        deltas[k] = float(va) - float(vb)
        by_family.setdefault(fam, []).append(k)

    all_ids = list(deltas.keys())
    point = sum(deltas[k] for k in all_ids) / len(all_ids)
    fam_deltas = [
        [deltas[item_id] for item_id in sorted(by_family[fam])]
        for fam in sorted(by_family.keys())
    ]

    rng = random.Random(seed)
    n_total = len(all_ids)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for group in fam_deltas:
            m = len(group)
            for _ in range(m):
                total += group[rng.randrange(m)]
        boot_means.append(total / n_total)
    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return point, boot_means[lo_idx], boot_means[hi_idx]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    # Pseudo-code
    # 1. Kiểm tra schema và miền -> ValueError. rows rỗng -> {}.
    # 2. Gom rows theo checkpoint. Với mỗi checkpoint (và với mỗi family trong by_family):
    #        pass_at_k: với mỗi id, n = số mẫu thường (greedy=False), c = số đúng;
    #                   trung bình pass_at_k(n, c, k) trên các id
    #        greedy_accuracy: trung bình correct trên các dòng greedy
    #        format_rate, truncation_rate, mean_length: trung bình trên mọi dòng
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not rows:
        return {}
    if not isinstance(k_list, (tuple, list)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence of unique positive ints")
    ks: list[int] = []
    for k in k_list:
        if type(k) is not int or k <= 0 or k in ks:
            raise ValueError("k_list must contain unique positive ints")
        ks.append(k)

    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        item_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")
        if not isinstance(ckpt, str) or not ckpt:
            raise ValueError("checkpoint must be non-empty str")
        if not isinstance(fam, str) or not fam:
            raise ValueError("family must be non-empty str")
        if not isinstance(item_id, str) or not item_id:
            raise ValueError("id must be non-empty str")
        if type(sample_idx) is not int or sample_idx < 0:
            raise ValueError("sample_idx must be non-negative int")
        if type(greedy) is not bool or type(formatted) is not bool or type(truncated) is not bool:
            raise ValueError("greedy, formatted, truncated must be bool")
        if type(correct) is not int or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if type(length) is not int or length < 0:
            raise ValueError("length must be non-negative int")

        ckpt_items = grouped.setdefault(ckpt, {})
        rec = ckpt_items.setdefault(
            item_id,
            {"family": fam, "seen_idx": set(), "regular": [], "greedy": []},
        )
        if rec["family"] != fam:
            raise ValueError(f"Inconsistent family for ({ckpt!r}, {item_id!r})")
        if sample_idx in rec["seen_idx"]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for ({ckpt!r}, {item_id!r})")
        rec["seen_idx"].add(sample_idx)
        entry = (correct, formatted, truncated, length)
        if greedy:
            rec["greedy"].append(entry)
        else:
            rec["regular"].append(entry)

    def _agg(items: list[dict]) -> dict:
        n_items = len(items)
        out: dict[str, float] = {}
        for k in ks:
            out[f"pass_at_{k}"] = (
                sum(
                    pass_at_k(len(it["regular"]), sum(r[0] for r in it["regular"]), k)
                    for it in items
                )
                / n_items
            )
        all_reg = [r for it in items for r in it["regular"]]
        out["greedy_accuracy"] = sum(it["greedy"][0][0] for it in items) / n_items
        out["format_rate"] = sum(1 for r in all_reg if r[1]) / len(all_reg)
        out["truncation_rate"] = sum(1 for r in all_reg if r[2]) / len(all_reg)
        out["mean_length"] = sum(r[3] for r in all_reg) / len(all_reg)
        return out

    result: dict[str, dict] = {}
    max_k = max(ks)
    for ckpt in sorted(grouped.keys()):
        items_map = grouped[ckpt]
        for item_id, rec in items_map.items():
            if len(rec["greedy"]) != 1:
                raise ValueError(f"Expected exactly 1 greedy row for ({ckpt!r}, {item_id!r})")
            if not rec["regular"]:
                raise ValueError(f"Expected at least 1 regular row for ({ckpt!r}, {item_id!r})")
            if len(rec["regular"]) < max_k:
                raise ValueError(f"n={len(rec['regular'])} < max k={max_k} for ({ckpt!r}, {item_id!r})")

        all_items = [items_map[item_id] for item_id in sorted(items_map.keys())]
        by_fam_items: dict[str, list[dict]] = {}
        for rec in all_items:
            by_fam_items.setdefault(rec["family"], []).append(rec)
        ckpt_summary = _agg(all_items)
        ckpt_summary["by_family"] = {
            fam: _agg(by_fam_items[fam]) for fam in sorted(by_fam_items.keys())
        }
        result[ckpt] = ckpt_summary
    return result
