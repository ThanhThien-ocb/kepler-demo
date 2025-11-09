#!/usr/bin/env python3
# collect_exec_latencies.py — RCE Phase 2
# ----------------------------------------
# Đọc plans_candidates.json hoặc thư mục candidate_plans/
# Thực thi từng query + hint bằng EXPLAIN ANALYZE (FORMAT JSON)
# Ghi lại runtime / status, hỗ trợ checkpoint định kỳ, resume, skip query nặng
# ----------------------------------------

import os, json, time, random, psycopg2
from tqdm import tqdm

# ================= Config =================
DB = dict(
    dbname="stack",
    user="postgres",
    password="Postgres#123",
    host="localhost",
    port=5432,
)

CAND_FILE = os.environ.get("RCE_CAND_FILE", "execution_data/plans_candidates.json")
OUT_DIR = os.environ.get("RCE_OUT_DIR", "execution_data/results")
OUT_FILE = os.path.join(OUT_DIR, "latency_results.json")
PARTIAL_FILE = os.path.join(OUT_DIR, "latency_results.partial.json")

# Timeouts
STMT_TIMEOUT_MS = int(os.environ.get("RCE_STMT_TIMEOUT_MS", "5000"))
LOCK_TIMEOUT_MS = int(os.environ.get("RCE_LOCK_TIMEOUT_MS", "1000"))
IDLE_XACT_TIMEOUT = int(os.environ.get("RCE_IDLE_XACT_TIMEOUT_MS", "5000"))

CHECKPOINT_EVERY = int(os.environ.get("RCE_CHECKPOINT_EVERY", "50"))

# Performance / safety guards
MAX_PLANS_PER_QUERY = int(os.environ.get("RCE_MAX_PLANS_PER_QUERY", "80"))
MAX_TIMEOUTS_PER_QUERY = int(os.environ.get("RCE_MAX_TIMEOUTS_PER_QUERY", "5"))
MAX_ERRORS_PER_QUERY = int(os.environ.get("RCE_MAX_ERRORS_PER_QUERY", "5"))
MAX_QUERY_WALL_MS = int(os.environ.get("RCE_MAX_QUERY_WALL_MS", "60000"))  # 60s tổng cho 1 query
STOP_AFTER_OK = int(os.environ.get("RCE_STOP_AFTER_OK", "0"))

# Filtering options
EXCLUDE_PREFIX = os.environ.get("RCE_EXCLUDE_PREFIX", "")
INCLUDE_PREFIX = os.environ.get("RCE_INCLUDE_PREFIX", "")
SHUFFLE_CANDIDATES = os.environ.get("RCE_SHUFFLE", "1") == "1"


# ================= DB Helper =================
def db():
    opts = (
        f"-c statement_timeout={STMT_TIMEOUT_MS}ms "
        f"-c lock_timeout={LOCK_TIMEOUT_MS}ms "
        f"-c idle_in_transaction_session_timeout={IDLE_XACT_TIMEOUT}ms "
        f"-c max_parallel_workers_per_gather=0 "
        f"-c client_min_messages=warning"
    )
    conn = psycopg2.connect(**DB, options=opts)
    conn.autocommit = True
    return conn


def explain_analyze(conn, sql_text, hint=None):
    """Chạy EXPLAIN ANALYZE (FORMAT JSON) và trả về dict JSON đầu tiên."""
    q = f"/*+ {hint} */\n{sql_text}" if hint else sql_text
    with conn.cursor() as cur:
        cur.execute("SET LOCAL jit = off;")
        cur.execute("SET LOCAL statement_timeout = %s;", (f"{STMT_TIMEOUT_MS}ms",))
        cur.execute("SET LOCAL lock_timeout = %s;", (f"{LOCK_TIMEOUT_MS}ms",))
        cur.execute("SET LOCAL max_parallel_workers_per_gather = 0;")
        cur.execute("SET LOCAL client_min_messages = warning;")
        cur.execute("EXPLAIN (ANALYZE, FORMAT JSON) " + q)
        ret = cur.fetchone()[0]
        return ret[0] if isinstance(ret, list) else ret


def extract_latency(explain_json_obj):
    """Trích Execution Time hoặc Total Runtime từ JSON kế hoạch."""
    exec_time = explain_json_obj.get("Execution Time")
    if exec_time is None:
        exec_time = explain_json_obj.get("Total Runtime")
    return float(exec_time or 0.0)


# ================= Phase 2: Execution Profiling =================
def CollectExecutionData(items, limit=0):
    results = {}
    conn = None
    try:
        conn = db()
        total = len(items)
        for i, (qname, plans) in enumerate(tqdm(items, desc="Collecting execution data"), 1):
            if limit and i > limit:
                break

            if MAX_PLANS_PER_QUERY and len(plans) > MAX_PLANS_PER_QUERY:
                plans = plans[:MAX_PLANS_PER_QUERY]

            qres, timeouts, errors = [], 0, 0
            t_query0 = time.time()

            for item in plans:
                if (time.time() - t_query0) * 1000 > MAX_QUERY_WALL_MS:
                    tqdm.write(f"[{qname}] hit MAX_QUERY_WALL_MS; skipping remainder")
                    break
                if timeouts >= MAX_TIMEOUTS_PER_QUERY:
                    tqdm.write(f"[{qname}] too many timeouts; skipping remainder")
                    break
                if errors >= MAX_ERRORS_PER_QUERY:
                    tqdm.write(f"[{qname}] too many errors; skipping remainder")
                    break

                hint = item.get("hint")
                sql_text = item.get("sql")
                if not sql_text:
                    qres.append({"hint": hint, "latency_ms": None, "status": "missing-sql"})
                    continue

                try:
                    t0 = time.time()
                    ej = explain_analyze(conn, sql_text, hint)
                    lat = extract_latency(ej)
                    elapsed = (time.time() - t0) * 1000.0
                    qres.append({
                        "hint": hint,
                        "latency_ms": lat,
                        "elapsed_wall": round(elapsed, 2),
                        "status": "ok",
                    })

                    # Dừng sớm nếu đủ số OK
                    if STOP_AFTER_OK:
                        ok_count = sum(1 for x in qres if x.get("status") == "ok")
                        if ok_count >= STOP_AFTER_OK:
                            tqdm.write(f"[{qname}] reached {ok_count} ok plans; stopping early")
                            break

                except psycopg2.errors.QueryCanceled:
                    timeouts += 1
                    qres.append({"hint": hint, "latency_ms": None, "status": "timeout"})
                    try:
                        if not conn.closed:
                            conn.rollback()
                    except Exception:
                        pass
                except Exception as e:
                    errors += 1
                    qres.append({"hint": hint, "latency_ms": None, "status": f"error:{type(e).__name__}"})
                    tqdm.write(f"[{qname}] error: {type(e).__name__}: {e}")
                    try:
                        if not conn.closed:
                            conn.rollback()
                    except Exception:
                        pass

            results[qname] = qres

            # checkpoint định kỳ
            if i % CHECKPOINT_EVERY == 0:
                os.makedirs(OUT_DIR, exist_ok=True)
                with open(PARTIAL_FILE, "w", encoding="utf-8") as f:
                    json.dump(results, f)
                tqdm.write(f"[checkpoint] saved partial ({i}/{total})")

    finally:
        try:
            if conn and not conn.closed:
                conn.close()
        except Exception:
            pass
    return results


# ================== Main ==================
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=int(os.environ.get("RCE_LIMIT", "0")),
                        help="Giới hạn số query (0 = toàn bộ)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    print(f" Loading candidate plans from {CAND_FILE} ...")

    # --- Load candidate plans (support both file or directory) ---
    if os.path.isdir(CAND_FILE):
        items = []
        for fname in sorted(os.listdir(CAND_FILE)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(CAND_FILE, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                items.append((os.path.splitext(fname)[0], data))
            except Exception as e:
                print(f"Skip {fname}: {e}")
    else:
        with open(CAND_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        items = list(data.items())

    # Filter include/exclude
    if INCLUDE_PREFIX:
        items = [(k, v) for (k, v) in items if k.startswith(INCLUDE_PREFIX)]
    if EXCLUDE_PREFIX:
        items = [(k, v) for (k, v) in items if not k.startswith(EXCLUDE_PREFIX)]

    if SHUFFLE_CANDIDATES:
        random.seed(7)
        random.shuffle(items)

    # --- Resume: skip keys already in OUT_FILE ---
    done_keys = set()
    if os.path.exists(OUT_FILE):
        try:
            with open(OUT_FILE, "r", encoding="utf-8") as f:
                done = json.load(f)
            done_keys = set(done.keys())
        except Exception:
            done_keys = set()

    if done_keys:
        before = len(items)
        items = [(k, v) for (k, v) in items if k not in done_keys]
        print(f"⏭  Resume mode: skipping {before - len(items)} already-done queries")

    print(f"Loaded {len(items)} query instances after filtering.")

    try:
        results = CollectExecutionData(items, limit=args.limit)
    except KeyboardInterrupt:
        print("\n⏹ Interrupted. Saving partial results...")
        try:
            with open(OUT_FILE, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
        except Exception:
            pass
        raise

    # Merge với kết quả cũ (không mất dữ liệu trước đó)
    merged = {}
    if os.path.exists(OUT_FILE):
        try:
            with open(OUT_FILE, "r", encoding="utf-8") as f:
                merged = json.load(f)
        except Exception:
            merged = {}
    merged.update(results)

    with open(OUT_FILE, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2)

    total_plans = sum(len(v) for _, v in merged.items())
    ok = sum(sum(1 for x in v if x.get("status") == "ok") for v in merged.values())
    to = sum(sum(1 for x in v if x.get("status") == "timeout") for v in merged.values())
    print(f"✅ Saved latency results to: {OUT_FILE}")
    print(f"queries: {len(merged)}, plans: {total_plans}, ok: {ok}, timeout: {to}")


if __name__ == "__main__":
    main()
