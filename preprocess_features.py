#!/usr/bin/env python3
# preprocess_features.py (enhanced)
# Đọc plan_cover + candidate_plans → trích feature từ EXPLAIN JSON (Postgres)
# Xuất:
#  - artifacts/features_train.pkl  (dict: X, y, query_ids, hints, feature_names)
#  - artifacts/vocabularies.json   (thống kê node types xuất hiện)

import os, json, argparse, pickle, math
import numpy as np
from collections import Counter

# ---- Các nhóm node phổ biến trong EXPLAIN JSON (Postgres)
JOIN_NODES = {"Hash Join", "Merge Join", "Nested Loop", "Nest Loop"}
SCAN_NODES = {
    "Seq Scan", "Index Scan", "Index Only Scan",
    "Bitmap Heap Scan", "Bitmap Index Scan"
}
AGG_NODES  = {"Aggregate", "GroupAggregate", "HashAggregate"}
SORT_NODES = {"Sort"}
GATHER_NODES = {"Gather", "Gather Merge"}

# --------- Utilities ---------
def walk(node, fn):
    """DFS toàn bộ cây plan, gọi fn(n) trên mỗi node dict."""
    if not isinstance(node, dict):
        return
    fn(node)
    for k in ("Plans", "Inner Plan", "Outer Plan"):
        if k in node:
            v = node[k]
            if isinstance(v, list):
                for c in v:
                    walk(c, fn)
            elif isinstance(v, dict):
                walk(v, fn)

def children(n):
    kids = []
    for k in ("Plans", "Inner Plan", "Outer Plan"):
        v = n.get(k)
        if isinstance(v, list):
            kids.extend(v)
        elif isinstance(v, dict):
            kids.append(v)
    return kids

def subtree_depth(n):
    """Độ sâu cây con tính từ node n."""
    if not isinstance(n, dict):
        return 0
    ks = children(n)
    return 1 + (max(subtree_depth(c) for c in ks) if ks else 0)

# --------- Feature extractor (nâng cấp) ---------
def extract_basic_features(plan_dict):
    """
    Trả về (feat_dict, node_types_seen:set)
    Feature gồm:
      - tree_depth, total_nodes
      - count & ratio theo nhóm: scans/joins/aggs/sorts/gathers
      - join-type count/ratio: hash/merge/nl
      - totals & log1p: plan_rows/width/cost_total/cost_startup
      - averages per node: avg_*
      - max per node: max_plan_rows/max_plan_width/max_cost_total/max_cost_startup
      - cost/rows ratios: cost_per_row, startup_cost_ratio
      - interactions: joins_x_aggs, scans_x_sorts
      - presence flags: has_sort/has_gather/has_hashjoin/has_nljoin
      - depth theo nhóm: max_join_depth, max_scan_depth, max_agg_depth, max_sort_depth
      - n_relations (ước lượng từ "Relation Name")
    """
    out = Counter()
    seen_types = set()

    root = plan_dict.get("Plan", {})
    out["tree_depth"] = float(subtree_depth(root))

    total_nodes = 0
    join_type_counts = Counter()
    max_per = {"Plan Rows": 0.0, "Plan Width": 0.0, "Total Cost": 0.0, "Startup Cost": 0.0}
    grp_max_depth = {"join": 0, "scan": 0, "agg": 0, "sort": 0}
    relations = set()

    def fnum(x):
        try:
            return float(x or 0.0)
        except Exception:
            return 0.0

    def visit_with_depth(n, dep):
        nonlocal total_nodes
        if not isinstance(n, dict):
            return

        nt = n.get("Node Type")
        if nt:
            seen_types.add(nt)
            total_nodes += 1
            out[f"node::{nt}"] += 1

            # depth theo nhóm
            if "Join" in nt:
                grp_max_depth["join"] = max(grp_max_depth["join"], dep)
                if "Hash" in nt:
                    join_type_counts["hash"] += 1
                elif "Merge" in nt:
                    join_type_counts["merge"] += 1
                else:
                    join_type_counts["nl"] += 1
            elif nt in SCAN_NODES:
                grp_max_depth["scan"] = max(grp_max_depth["scan"], dep)
            elif nt in AGG_NODES:
                grp_max_depth["agg"] = max(grp_max_depth["agg"], dep)
            elif nt in SORT_NODES:
                grp_max_depth["sort"] = max(grp_max_depth["sort"], dep)

        # totals
        pr = fnum(n.get("Plan Rows"))
        pw = fnum(n.get("Plan Width"))
        tc = fnum(n.get("Total Cost"))
        sc = fnum(n.get("Startup Cost"))
        out["sum_plan_rows"]    += pr
        out["sum_plan_width"]   += pw
        out["sum_cost_total"]   += tc
        out["sum_cost_startup"] += sc

        # max per-node
        max_per["Plan Rows"]     = max(max_per["Plan Rows"], pr)
        max_per["Plan Width"]    = max(max_per["Plan Width"], pw)
        max_per["Total Cost"]    = max(max_per["Total Cost"], tc)
        max_per["Startup Cost"]  = max(max_per["Startup Cost"], sc)

        # ước lượng số bảng
        rn = n.get("Relation Name")
        if isinstance(rn, str) and rn:
            relations.add(rn)

        for c in children(n):
            visit_with_depth(c, dep + 1)

    visit_with_depth(root, 1)

    # nhóm coarse
    out["joins"]   = sum(out.get(f"node::{x}", 0.0) for x in JOIN_NODES)
    out["scans"]   = sum(out.get(f"node::{x}", 0.0) for x in SCAN_NODES)
    out["aggs"]    = sum(out.get(f"node::{x}", 0.0) for x in AGG_NODES)
    out["sorts"]   = sum(out.get(f"node::{x}", 0.0) for x in SORT_NODES)
    out["gathers"] = sum(out.get(f"node::{x}", 0.0) for x in GATHER_NODES)

    # derived
    total_nodes_f = float(total_nodes) if total_nodes > 0 else 1.0
    out["total_nodes"] = float(total_nodes)

    # ratios theo #node
    out["joins_ratio"]   = out["joins"]   / total_nodes_f
    out["scans_ratio"]   = out["scans"]   / total_nodes_f
    out["aggs_ratio"]    = out["aggs"]    / total_nodes_f
    out["sorts_ratio"]   = out["sorts"]   / total_nodes_f
    out["gathers_ratio"] = out["gathers"] / total_nodes_f

    # join-type ratios
    h = float(join_type_counts["hash"])
    m = float(join_type_counts["merge"])
    nl = float(join_type_counts["nl"])
    jt = h + m + nl if (h + m + nl) > 0 else 1.0
    out["hash_join_ratio"]  = h  / jt
    out["merge_join_ratio"] = m  / jt
    out["nl_join_ratio"]    = nl / jt

    # averages per node
    out["avg_rows"]         = out.get("sum_plan_rows", 0.0)    / total_nodes_f
    out["avg_width"]        = out.get("sum_plan_width", 0.0)   / total_nodes_f
    out["avg_cost_total"]   = out.get("sum_cost_total", 0.0)   / total_nodes_f
    out["avg_cost_startup"] = out.get("sum_cost_startup", 0.0) / total_nodes_f

    # max per node
    out["max_plan_rows"]     = max_per["Plan Rows"]
    out["max_plan_width"]    = max_per["Plan Width"]
    out["max_cost_total"]    = max_per["Total Cost"]
    out["max_cost_startup"]  = max_per["Startup Cost"]

    # log1p of totals
    for k in ("sum_plan_rows", "sum_plan_width", "sum_cost_total", "sum_cost_startup"):
        v = float(out.get(k, 0.0))
        out[f"log1p::{k}"] = math.log1p(max(0.0, v))

    # ratios cost/rows
    denom_rows = max(1e-9, out.get("sum_plan_rows", 0.0))
    denom_cost = max(1e-9, out.get("sum_cost_total", 0.0))
    out["cost_per_row"]       = out.get("sum_cost_total", 0.0)   / denom_rows
    out["startup_cost_ratio"] = out.get("sum_cost_startup", 0.0) / denom_cost

    # interactions
    out["joins_x_aggs"]  = out["joins"]  * out["aggs"]
    out["scans_x_sorts"] = out["scans"]  * out["sorts"]

    # presence flags
    out["has_sort"]      = 1.0 if out["sorts"]   > 0 else 0.0
    out["has_gather"]    = 1.0 if out["gathers"] > 0 else 0.0
    out["has_hashjoin"]  = 1.0 if h > 0 else 0.0
    out["has_nljoin"]    = 1.0 if nl > 0 else 0.0

    # depth theo nhóm
    out["max_join_depth"] = float(grp_max_depth["join"])
    out["max_scan_depth"] = float(grp_max_depth["scan"])
    out["max_agg_depth"]  = float(grp_max_depth["agg"])
    out["max_sort_depth"] = float(grp_max_depth["sort"])

    # #quan hệ (ước lượng #bảng)
    out["n_relations"] = float(len(relations))

    return dict(out), seen_types

# --------- Candidate plans loader ---------
def load_candidates(cand_dir):
    """Đọc thư mục JSON candidate plans → {query_key: {hint: item_json}}"""
    idx = {}
    for fn in sorted(os.listdir(cand_dir)):
        if not fn.endswith(".json"):
            continue
        q = os.path.splitext(fn)[0]
        with open(os.path.join(cand_dir, fn), "r", encoding="utf-8") as f:
            arr = json.load(f)
        m = {}
        for it in arr:
            m[it.get("hint")] = it
        idx[q] = m
    return idx

# --------- Main ---------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cover", required=True, help="artifacts/plan_cover.json")
    ap.add_argument("--cands", required=True, help="execution_data/candidate_plans")
    ap.add_argument("--out-feats", default="artifacts/features_train.pkl")
    ap.add_argument("--out-voc", default="artifacts/vocabularies.json")
    args = ap.parse_args()

    with open(args.cover, "r", encoding="utf-8") as f:
        cover = json.load(f)
    cand_idx = load_candidates(args.cands)

    rows = []
    node_vocab = Counter()

    # cover: {query_key: [ {hint, latency_ms, ...}, ... ]}
    for q, lst in cover.items():
        cands = cand_idx.get(q, {})
        for rec in lst:
            if rec.get("latency_ms") is None:
                continue
            hint = rec.get("hint")
            cand = cands.get(hint)
            if not cand or not cand.get("plan"):
                continue

            plan = cand["plan"]
            feats, seen = extract_basic_features(plan)
            node_vocab.update(seen)

            y = float(rec["latency_ms"])
            rows.append((q, hint, feats, y))

    if not rows:
        raise SystemExit("❌ Không thu được hàng nào. Kiểm tra khóa 'hint' và 'latency_ms' trong cover/candidates.")

    # Build feature space
    feat_keys = set()
    for _, _, fd, _ in rows:
        feat_keys.update(fd.keys())
    feat_keys = sorted(feat_keys)

    X = np.zeros((len(rows), len(feat_keys)), dtype=float)
    y = np.zeros((len(rows),), dtype=float)
    qids, hints = [], []

    key_index = {k: i for i, k in enumerate(feat_keys)}
    for i, (q, h, fd, yy) in enumerate(rows):
        qids.append(q)
        hints.append(h)
        y[i] = yy
        for k, v in fd.items():
            X[i, key_index[k]] = float(v)

    os.makedirs(os.path.dirname(args.out_feats) or ".", exist_ok=True)
    with open(args.out_feats, "wb") as f:
        pickle.dump({
            "X": X,
            "y": y,
            "query_ids": qids,
            "hints": hints,
            "feature_names": feat_keys
        }, f)

    with open(args.out_voc, "w", encoding="utf-8") as f:
        json.dump({"node_types": sorted(list(node_vocab.keys()))}, f, indent=2, ensure_ascii=False)

    print(f"✅ features -> {args.out_feats}  | samples={len(rows)}  dims={len(feat_keys)}")
    print(f"✅ vocab    -> {args.out_voc}     | node_types={len(node_vocab)}")

if __name__ == "__main__":
    main()
