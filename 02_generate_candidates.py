#!/usr/bin/env python3
# 00_generate_candidates.py — RCE generate candidates with strong hints

import os, json, random, psycopg2
from tqdm import tqdm

# ================== Config ==================
DB = dict(dbname="stack", user="postgres", password="Postgres#123", host="localhost", port=5432)

# Thư mục chứa các .sql (mặc định mini)
QUERIES_DIR = os.environ.get("QUERIES_DIR", "queries/_mini")

OUT_DIR = os.environ.get("OUT_DIR", "artifacts")
OUT_FILE = os.environ.get("OUT_FILE", os.path.join(OUT_DIR, "plans_candidates.json"))

# Hyperparams (paper §4 / Table 1)
G = int(os.environ.get("RCE_G", 3))     # generations
S = int(os.environ.get("RCE_S", 20))    # base plans sampled / gen
N = int(os.environ.get("RCE_N", 20))    # perturbations / base plan
B_BASE = float(os.environ.get("RCE_B", 10))  # exponent base (đổi tên b -> B_BASE để tránh xung đột)
m = int(os.environ.get("RCE_M", 3))     # exponent range => [B_BASE^-m .. B_BASE^+m]

# Seed có thể override qua env RCE_SEED
random.seed(int(os.environ.get("RCE_SEED", "7")))

# ================== DB helpers ==================
def db():
    c = psycopg2.connect(**DB)
    c.autocommit = True
    return c

def explain_json(conn, sql_text, hint=None):
    with conn.cursor() as cur:
        q = f"/*+ {hint} */\n{sql_text}" if hint else sql_text
        cur.execute(f"EXPLAIN (FORMAT JSON) {q}")
        return cur.fetchone()[0][0]  # first JSON object

# ========== Utilities: extract relation aliases ==========
def collect_rel_aliases(plan_node, acc):
    if not isinstance(plan_node, dict):
        return
    if "Relation Name" in plan_node:
        rel = plan_node.get("Relation Name")
        alias = plan_node.get("Alias", rel)
        acc.add(alias)
    for k in ("Plans", "Inner Plan", "Outer Plan"):
        if k in plan_node:
            v = plan_node[k]
            if isinstance(v, list):
                for p in v:
                    collect_rel_aliases(p, acc)
            else:
                collect_rel_aliases(v, acc)

def plan_relations(plan_json):
    acc = set()
    collect_rel_aliases(plan_json["Plan"], acc)
    return sorted(acc)

# ================== RCE Core ==================
def WorkloadCandidateGeneration(W):
    P = {}
    with db() as conn:
        for qname, sql_text in tqdm(W.items(), desc="RCE over workload"):
            try:
                P[qname] = RowCountEvolution(conn, qname, sql_text)
            except Exception as e:
                tqdm.write(f"[{qname}] failed: {e}")
    return P

def RowCountEvolution(conn, qname, sql_text):
    # Base plan
    p0 = explain_json(conn, sql_text)
    rels = plan_relations(p0)
    r0 = {r: 1.0 for r in rels}
    C_prev = [(p0, "", r0)]
    C_all  = list(C_prev)
    seen = {json.dumps(p0["Plan"], sort_keys=True)}

    for _ in range(1, G + 1):
        base = random.sample(C_prev, k=min(S, len(C_prev)))
        C_curr = []
        for (_p, _hint, rmap) in base:
            for _ in range(N):
                rmap_new = dict(rmap)
                if not rmap_new:
                    continue

                # perturb ~60% relations
                k_rel = max(1, int(len(rmap_new) * 0.6))
                for rel in random.sample(list(rmap_new.keys()), k=k_rel):
                    e = random.randint(-m, m)
                    f = max(0.0001, min((B_BASE ** e), 1e6))
                    rmap_new[rel] = f

                # ===== Strong Hints =====
                rows_parts = [f"Rows({rel} {rmap_new[rel]:.4f})" for rel in rmap_new]
                hint_parts = rows_parts[:]
                rels_list = list(rmap_new.keys())

                # 1) ép thứ tự join
                if len(rels_list) >= 2:
                    order = random.sample(rels_list, k=len(rels_list))
                    hint_parts.append("Leading(" + " ".join(order) + ")")

                    # 2) ép phương pháp join cho 1 cặp ngẫu nhiên
                    a, b_ = random.sample(rels_list, 2)  # đổi b -> b_ để không đụng B_BASE
                    hint_parts.append(random.choice([
                        f"HashJoin({a} {b_})",
                        f"MergeJoin({a} {b_})",
                        f"NestLoop({a} {b_})",
                    ]))

                # 3) ép kiểu scan
                if len(rels_list) >= 1:
                    t = random.choice(rels_list)
                    hint_parts.append(random.choice([f"SeqScan({t})", f"IndexScan({t})"]))
                if len(rels_list) >= 2 and random.random() < 0.5:
                    t2 = random.choice([x for x in rels_list if x != t])
                    hint_parts.append(random.choice([f"SeqScan({t2})", f"IndexScan({t2})"]))

                # 4) ép GUC planner-level
                if random.random() < 0.7: hint_parts.append("Set(enable_hashjoin off)")
                if random.random() < 0.7: hint_parts.append("Set(enable_mergejoin off)")
                if random.random() < 0.7: hint_parts.append("Set(enable_nestloop on)")
                if random.random() < 0.3: hint_parts.append("Set(random_page_cost 8.0)")
                if random.random() < 0.3: hint_parts.append("Set(cpu_tuple_cost 0.5)")
                if random.random() < 0.3: hint_parts.append("Set(enable_indexscan on)")

                hint_str = " ".join(hint_parts)
                # ========================

                try:
                    plan_new = explain_json(conn, sql_text, hint=hint_str)
                    sig_new = json.dumps(plan_new["Plan"], sort_keys=True)
                    if sig_new not in seen:
                        C_curr.append((plan_new, hint_str, rmap_new))
                        seen.add(sig_new)
                except Exception as e:
                    tqdm.write(f"[{qname}] skip hint: {e}")
                    continue

        C_all.extend(C_curr)
        C_prev = C_curr if C_curr else C_prev

    # Pack result
    result = [{"type": "default", "hint": None, "plan": C_all[0][0]}]
    for plan_json, hint_str, _ in C_all[1:]:
        result.append({"type": "perturbed", "hint": hint_str, "plan": plan_json})
    return result

# ================== Load workload ==================
def load_workload(limit:int=0, match:str=""):
    files = []
    for root, _, filenames in os.walk(QUERIES_DIR):
        for f in filenames:
            if f.endswith(".sql"):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, QUERIES_DIR).replace(os.sep, "/")
                if match and (match not in rel):
                    continue
                files.append(full)

    if limit > 0:
        files = files[:limit]

    W = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            qname = os.path.relpath(fp, QUERIES_DIR).replace(os.sep, "_").replace(".sql", "")
            W[qname] = f.read().strip()
    return W

# ================== Main ==================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=int(os.environ.get("RCE_LIMIT", "0")),
                        help="Giới hạn số file SQL (0 = không giới hạn)")
    parser.add_argument("--match", type=str, default=os.environ.get("RCE_MATCH", ""),
                        help="Lọc theo chuỗi con trong đường dẫn tương đối (vd: 'q14/')")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    W = load_workload(limit=args.limit, match=args.match)
    print(f"Found {len(W)} query templates/instances from {QUERIES_DIR}")
    if not W:
        print("No .sql found. Abort to avoid empty output.")
        return

    P = WorkloadCandidateGeneration(W)
    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(P, f, indent=2)
    print(f"✅ Saved candidate plans to: {OUT_FILE}")

if __name__ == "__main__":
    main()
