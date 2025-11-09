#!/usr/bin/env python3
# 00_generate_candidates_split.py — Generate candidate plans & save per-query JSON
# -------------------------------------------------------------------------------
# • Đọc tất cả file .sql trong queries/so_queries/
# • Sinh các candidate plans bằng RCE (RowCount Evolution)
# • Lưu từng query vào execution_data/candidate_plans/{query_id}.json
# -------------------------------------------------------------------------------

import os, json, random, hashlib, psycopg2
from tqdm import tqdm

# ================= Config =================
DB = dict(dbname="stack", user="postgres", password="Postgres#123",
          host="localhost", port=5432)

QUERIES_DIR = os.environ.get("QUERIES_DIR", "queries/so_queries")
OUT_DIR      = os.environ.get("OUT_DIR", "execution_data/candidate_plans")
os.makedirs(OUT_DIR, exist_ok=True)

# Hyperparams
G = int(os.environ.get("RCE_G", 3))
S = int(os.environ.get("RCE_S", 20))
N = int(os.environ.get("RCE_N", 20))
B_BASE = float(os.environ.get("RCE_B", 10))
m = int(os.environ.get("RCE_M", 3))
SEED = int(os.environ.get("RCE_SEED", "7"))
random.seed(SEED)

# Timeout (ms)
STMT_TIMEOUT_MS   = int(os.environ.get("RCE_STMT_TIMEOUT_MS", "5000"))
LOCK_TIMEOUT_MS   = int(os.environ.get("RCE_LOCK_TIMEOUT_MS", "1000"))
IDLE_XACT_TIMEOUT = int(os.environ.get("RCE_IDLE_XACT_TIMEOUT_MS", "5000"))
PARALLEL_GATHER   = os.environ.get("RCE_MAX_PARALLEL_GATHER", "0")
CHECKPOINT_EVERY  = int(os.environ.get("RCE_CHECKPOINT_EVERY", "100"))

# ================= Helpers =================
def plan_signature(plan_dict):
    s = json.dumps(plan_dict, sort_keys=True, separators=(",", ":"))
    return hashlib.md5(s.encode("utf-8")).hexdigest()

def db():
    opts = (
        f"-c statement_timeout={STMT_TIMEOUT_MS}ms "
        f"-c lock_timeout={LOCK_TIMEOUT_MS}ms "
        f"-c idle_in_transaction_session_timeout={IDLE_XACT_TIMEOUT}ms "
        f"-c max_parallel_workers_per_gather={PARALLEL_GATHER}"
    )
    conn = psycopg2.connect(**DB, options=opts)
    conn.autocommit = True
    return conn

def explain_json(conn, sql_text, hint=None):
    q = f"/*+ {hint} */\n{sql_text}" if hint else sql_text
    with conn.cursor() as cur:
        cur.execute("SET LOCAL client_min_messages = warning;")
        cur.execute("EXPLAIN (FORMAT JSON) " + q)
        return cur.fetchone()[0][0]

# ========= extract relation aliases =========
def collect_rel_aliases(plan_node, acc):
    if not isinstance(plan_node, dict): return
    if "Relation Name" in plan_node:
        alias = plan_node.get("Alias", plan_node["Relation Name"])
        acc.add(alias)
    for k in ("Plans", "Inner Plan", "Outer Plan"):
        v = plan_node.get(k)
        if isinstance(v, list):
            for p in v: collect_rel_aliases(p, acc)
        elif isinstance(v, dict):
            collect_rel_aliases(v, acc)

def plan_relations(plan_json):
    acc = set()
    collect_rel_aliases(plan_json["Plan"], acc)
    return sorted(acc)

# ================= Core =================
def RowCountEvolution(conn, qname, sql_text):
    p0 = explain_json(conn, sql_text)
    rels = plan_relations(p0)
    r0 = {r: 1.0 for r in rels}
    C_prev = [(p0, "", r0)]
    C_all = list(C_prev)
    seen = {plan_signature(p0["Plan"])}

    for _ in range(1, G + 1):
        base = random.sample(C_prev, k=min(S, len(C_prev)))
        C_curr = []
        for (_p, _hint, rmap) in base:
            for _ in range(N):
                rmap_new = dict(rmap)
                if not rmap_new: continue
                # perturb 60%
                k_rel = max(1, int(len(rmap_new)*0.6))
                for rel in random.sample(list(rmap_new.keys()), k=k_rel):
                    e = random.randint(-m, m)
                    f = max(0.0001, min((B_BASE**e), 1e6))
                    rmap_new[rel] = f

                # strong hints
                hint_parts = [f"Rows({r} {rmap_new[r]:.4f})" for r in rmap_new]
                rels_list = list(rmap_new.keys())
                if len(rels_list) >= 2:
                    order = random.sample(rels_list, len(rels_list))
                    hint_parts.append("Leading(" + " ".join(order) + ")")
                    a, b = random.sample(rels_list, 2)
                    hint_parts.append(random.choice([
                        f"HashJoin({a} {b})", f"MergeJoin({a} {b})", f"NestLoop({a} {b})"
                    ]))
                # scan type
                t = random.choice(rels_list)
                hint_parts.append(random.choice([f"SeqScan({t})", f"IndexScan({t})"]))
                # planner GUC
                if random.random() < 0.7: hint_parts.append("Set(enable_hashjoin off)")
                if random.random() < 0.7: hint_parts.append("Set(enable_mergejoin off)")
                if random.random() < 0.7: hint_parts.append("Set(enable_nestloop on)")

                hint_str = " ".join(hint_parts)

                try:
                    plan_new = explain_json(conn, sql_text, hint_str)
                    sig_new = plan_signature(plan_new["Plan"])
                    if sig_new not in seen:
                        C_curr.append((plan_new, hint_str, rmap_new))
                        seen.add(sig_new)
                except Exception:
                    try:
                        if not conn.closed: conn.rollback()
                    except Exception: pass
                    continue
        C_all.extend(C_curr)
        C_prev = C_curr if C_curr else C_prev

    result = [{"type": "default", "hint": None, "plan": C_all[0][0], "sql": sql_text}]
    for p, h, _ in C_all[1:]:
        result.append({"type": "perturbed", "hint": h, "plan": p, "sql": sql_text})
    return result

# ================= Load workload =================
def load_workload(limit=0, match=""):
    files = []
    for root, _, fns in os.walk(QUERIES_DIR):
        for f in fns:
            if f.endswith(".sql"):
                full = os.path.join(root, f)
                rel = os.path.relpath(full, QUERIES_DIR).replace(os.sep, "_").replace(".sql", "")
                if match and match not in rel: continue
                files.append(full)
    if limit>0: files = files[:limit]
    W = {}
    for fp in files:
        with open(fp, "r", encoding="utf-8") as f:
            qname = os.path.relpath(fp, QUERIES_DIR).replace(os.sep, "_").replace(".sql", "")
            W[qname] = f.read().strip()
    return W

# ================= Main =================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=int(os.environ.get("RCE_LIMIT", "0")))
    parser.add_argument("--match", type=str, default=os.environ.get("RCE_MATCH", ""))
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    W = load_workload(limit=args.limit, match=args.match)
    print(f"Found {len(W)} queries from {QUERIES_DIR}")
    if not W:
        print("No .sql found. Abort.")
        return

    conn = db()
    for i, (qname, sql_text) in enumerate(tqdm(W.items(), desc="Generating plans"), 1):
        try:
            plans = RowCountEvolution(conn, qname, sql_text)
            out_file = os.path.join(OUT_DIR, f"{qname}.json")
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(plans, f, indent=2)
            tqdm.write(f" Saved {len(plans)} plans → {out_file}")
        except Exception as e:
            tqdm.write(f"[{qname}] failed: {type(e).__name__}: {e}")
            try:
                if conn.closed: conn = db()
            except Exception:
                conn = db()

        if i % CHECKPOINT_EVERY == 0:
            tqdm.write(f"[checkpoint] processed {i} queries")

    if conn and not conn.closed:
        conn.close()
    print(f" Done. All files saved under {OUT_DIR}/")

if __name__ == "__main__":
    main()
