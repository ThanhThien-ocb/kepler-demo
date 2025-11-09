#!/usr/bin/env python3
# build_plan_cover.py
# Từ exec_latencies_labeled.csv (bước 20) + candidate_plans/ -> plan_cover.json
# plan_cover: { query_id: [ {hint,is_default,latency_ms,sql,has_plan} , ... ] }

import os, json, csv, argparse

def load_candidates(cand_dir):
    idx = {}  # qname -> hint -> candidate item
    if not os.path.isdir(cand_dir):
        return idx
    for fn in sorted(os.listdir(cand_dir)):
        if not fn.endswith(".json"): continue
        qname = os.path.splitext(fn)[0]
        arr = json.load(open(os.path.join(cand_dir, fn), "r", encoding="utf-8"))
        m = {}
        for it in arr:
            m[it.get("hint")] = it
        idx[qname] = m
    return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lat", required=True, help="artifacts/exec_latencies_labeled.csv (bước 20)")
    ap.add_argument("--cands", required=True, help="execution_data/candidate_plans (thư mục)")
    ap.add_argument("--out", default="artifacts/plan_cover.json")
    args = ap.parse_args()

    cand_idx = load_candidates(args.cands)
    cover = {}

    with open(args.lat, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            q = row["query_id"]
            hint = row["hint"] or None
            is_def = int(row.get("is_default", "0"))
            lat = float(row["latency_ms"]) if row.get("latency_ms") else None
            sql = row.get("sql") or ""

            has_plan = False
            if q in cand_idx and hint in cand_idx[q]:
                has_plan = True
                if not sql:
                    sql = cand_idx[q][hint].get("sql") or ""

            cover.setdefault(q, []).append({
                "hint": hint,
                "is_default": is_def,
                "latency_ms": lat,
                "sql": sql,
                "has_plan": has_plan
            })

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(cover, open(args.out, "w", encoding="utf-8"), indent=2)
    print(f"✅ wrote plan cover -> {args.out}  (queries: {len(cover)})")

if __name__ == "__main__":
    main()
