#!/usr/bin/env python3
# 20_prune_plans_pcp.py
# ----------------------
# Đọc latency_results.json (Bước 2) và (tuỳ chọn) bộ candidate plans
# => Lọc bỏ timeout/error, giữ default + top-K perturbed (PCP-style)
# => Xuất CSV gắn nhãn cho training (per-query)
#
# Hỗ trợ:
# - CAND có thể là 1 file JSON gộp hoặc cả thư mục *.json (mỗi query một file)
# - Nếu không đưa CAND, script vẫn chạy được (không có plan JSON/SQL ở output)
#
# CSV columns:
#   query_id, plan_rank, is_default, hint, latency_ms, status, sql (opt), plan_sig (opt)
# ----------------------

import os, json, csv, argparse, hashlib

def load_candidates(src):
    """Trả về dict: qname -> list[ {type, hint, plan, sql} ].
       src có thể là file JSON hoặc directory chứa *.json"""
    if not src:
        return {}
    if os.path.isdir(src):
        out = {}
        for fn in sorted(os.listdir(src)):
            if not fn.endswith(".json"): 
                continue
            path = os.path.join(src, fn)
            try:
                data = json.load(open(path, "r", encoding="utf-8"))
                out[os.path.splitext(fn)[0]] = data
            except Exception as e:
                print(f"skip {fn}: {e}")
        return out
    else:
        return json.load(open(src, "r", encoding="utf-8"))

def load_latencies(path):
    """latency_results.json từ Bước 2: qname -> list[{hint, latency_ms, status, ...}]"""
    return json.load(open(path, "r", encoding="utf-8"))

def plan_signature(plan_dict) -> str:
    """hash ổn định cho hình dạng plan (nếu có)"""
    try:
        s = json.dumps(plan_dict, sort_keys=True, separators=(",", ":"))
        return hashlib.md5(s.encode("utf-8")).hexdigest()
    except Exception:
        return ""

def index_candidates_for_lookup(cand_dict):
    """Tạo map: qname -> {hint_str or None -> (idx, cand_item)} để join nhanh"""
    idx = {}
    for q, arr in cand_dict.items():
        m = {}
        for i, it in enumerate(arr or []):
            key = it.get("hint")
            m[key] = (i, it)
        idx[q] = m
    return idx

def prune_one_query(qname, results, cand_idx, top_k):
    """PCP-style: giữ default + top-K perturbed OK theo latency tăng dần"""
    # 1) lọc các bản ghi ok
    oks = [r for r in results if r.get("status") == "ok" and r.get("latency_ms") is not None]
    if not oks:
        return []

    # 2) tách default vs perturbed theo hint
    def is_default_entry(r): return r.get("hint") in (None, "", "None")

    default_list = [r for r in oks if is_default_entry(r)]
    perturbed    = [r for r in oks if not is_default_entry(r)]

    # chọn 1 default tốt nhất (nếu có nhiều bản ghi default)
    default_list.sort(key=lambda x: x.get("latency_ms", 1e18))
    chosen = []
    if default_list:
        chosen.append(default_list[0])

    # 3) chọn top-K perturbed theo latency
    perturbed.sort(key=lambda x: x.get("latency_ms", 1e18))
    if top_k > 0:
        perturbed = perturbed[:top_k]

    chosen.extend(perturbed)

    # 4) enrich bằng SQL/plan_sig (nếu có candidate index)
    out_rows = []
    by_hint = cand_idx.get(qname, {}) if cand_idx else {}
    for rank, rec in enumerate(chosen, 1):
        hint = rec.get("hint")
        is_def = 1 if is_default_entry(rec) else 0
        sql_text, sig = "", ""
        if by_hint and hint in by_hint:
            _idx, item = by_hint[hint]
            sql_text = item.get("sql") or ""
            sig = plan_signature(item.get("plan", {}).get("Plan", {})) or ""
        out_rows.append({
            "query_id": qname,
            "plan_rank": rank,
            "is_default": is_def,
            "hint": "" if hint in (None, "None") else hint,
            "latency_ms": float(rec.get("latency_ms", 0.0)),
            "status": rec.get("status", "ok"),
            "sql": sql_text,
            "plan_sig": sig,
        })
    return out_rows

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--latencies", required=True,
                    help="Path tới execution_data/results/latency_results.json (Bước 2)")
    ap.add_argument("--candidates", default="",
                    help="(Tuỳ chọn) File JSON gộp hoặc folder candidate_plans/ để bổ sung SQL/plan_sig")
    ap.add_argument("--out", default="artifacts/exec_latencies_labeled.csv",
                    help="Đường dẫn CSV đầu ra")
    ap.add_argument("--topk", type=int, default=int(os.environ.get("PCP_TOPK", "20")),
                    help="Số perturbed plan giữ lại / query (mặc định 20)")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    print(f" Loading latencies: {args.latencies}")
    lat = {}
    lat_files = args.latencies.split(",")  # cho phép nhập nhiều file, ngăn cách bằng dấu phẩy
    for path in lat_files:
        path = path.strip()
        if not path or not os.path.exists(path):
            continue
        print(f"📥 Loading latencies: {path}")
        data = load_latencies(path)
        lat.update(data)
    cand = {}
    cand_idx = {}
    if args.candidates:
        print(f"Loading candidates: {args.candidates}")
        cand = load_candidates(args.candidates)
        cand_idx = index_candidates_for_lookup(cand)

    print(f" Pruning with topK={args.topk} ...")
    kept_rows = []
    q_total = len(lat)
    q_ok = 0
    for qname, arr in lat.items():
        rows = prune_one_query(qname, arr, cand_idx, args.topk)
        if rows:
            kept_rows.extend(rows)
            q_ok += 1

    # Ghi CSV
    print(f" Writing CSV: {args.out}  (queries with data: {q_ok}/{q_total}, rows: {len(kept_rows)})")
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "query_id", "plan_rank", "is_default", "hint",
            "latency_ms", "status", "sql", "plan_sig"
        ])
        w.writeheader()
        for r in kept_rows:
            w.writerow(r)

    # In thống kê nhỏ
    import statistics as st
    by_q = {}
    for r in kept_rows:
        by_q.setdefault(r["query_id"], []).append(r)
    sizes = [len(v) for v in by_q.values()]
    if sizes:
        print(f" plans/query kept -> min:{min(sizes)}  median:{int(st.median(sizes))}  max:{max(sizes)}")
    print("✅ Done.")

if __name__ == "__main__":
    main()
