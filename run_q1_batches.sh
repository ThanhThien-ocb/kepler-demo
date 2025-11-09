#!/usr/bin/env bash
set -euo pipefail

# ==== CONFIG ====
CAND_SRC_DIR="execution_data/candidate_plans"     # nơi chứa từng file q1_*.json
OUT_ROOT="execution_data/results_q1_reindexed"    # thư mục kết quả chung
BATCH_SIZE="${BATCH_SIZE:-10}"                    # số file mỗi lô (có thể export BATCH_SIZE=20)
STMT_TIMEOUT_MS="${RCE_STMT_TIMEOUT_MS:-60000}"
LOCK_TIMEOUT_MS="${RCE_LOCK_TIMEOUT_MS:-2000}"
MAX_PLANS="${RCE_MAX_PLANS_PER_QUERY:-80}"
MAX_TO="${RCE_MAX_TIMEOUTS_PER_QUERY:-10}"
MAX_ERR="${RCE_MAX_ERRORS_PER_QUERY:-10}"
MAX_WALL_MS="${RCE_MAX_QUERY_WALL_MS:-900000}"    # 15 phút / query
SHUFFLE="${RCE_SHUFFLE:-0}"
STOP_AFTER_OK="${RCE_STOP_AFTER_OK:-40}"          # 0 = tắt, >0 = dừng sớm khi đủ ok plans

# ==== PREP ====
mkdir -p "$OUT_ROOT" logs tmp/q1_batches
: > logs/q1.batches.index.txt

# Liệt kê danh sách file q1_*.json
mapfile -t ALL_FILES < <(ls -1 "$CAND_SRC_DIR"/q1_*.json 2>/dev/null | sort)
TOTAL="${#ALL_FILES[@]}"
if [ "$TOTAL" -eq 0 ]; then
  echo "❌ Không thấy file q1_*.json trong $CAND_SRC_DIR"; exit 1
fi
echo "🔎 Found $TOTAL q1 files in $CAND_SRC_DIR"

# Tùy chọn xáo trộn thứ tự (để lấy mẫu đa dạng)
if [ "$SHUFFLE" = "1" ]; then
  mapfile -t ALL_FILES < <(printf "%s\n" "${ALL_FILES[@]}" | shuf)
fi

# ==== LOOP BATCHES ====
BATCH_IDX=0
START=0
while [ "$START" -lt "$TOTAL" ]; do
  END=$(( START + BATCH_SIZE - 1 ))
  [ "$END" -ge "$TOTAL" ] && END=$(( TOTAL - 1 ))
  BATCH_IDX=$(( BATCH_IDX + 1 ))

  BATCH_DIR="tmp/q1_batches/batch_${BATCH_IDX}"
  BATCH_OUT="${OUT_ROOT}_batch_${BATCH_IDX}"
  LOG_FILE="logs/q1.batch_${BATCH_IDX}.log"

  mkdir -p "$BATCH_DIR" "$BATCH_OUT"

  # Nếu đã chạy batch này trước đó và có file kết quả → bỏ qua
  if [ -s "$BATCH_OUT/latency_results.json" ]; then
    echo "⏭  Skip Batch #$BATCH_IDX (đã có $BATCH_OUT/latency_results.json)"
    START=$(( END + 1 ))
    continue
  fi

  # Chuẩn bị batch
  rm -f "$BATCH_DIR"/*.json
  printf "%s\n" "${ALL_FILES[@]:$START:$(( END-START+1 ))}" | xargs -I{} cp "{}" "$BATCH_DIR"/

  echo "🚀 Batch #$BATCH_IDX: files $((START+1))..$((END+1)) / $TOTAL  →  $BATCH_OUT"
  echo "Batch #$BATCH_IDX | range: $START..$END" >> logs/q1.batches.index.txt

  # Chạy collect cho batch
  env \
    RCE_CAND_FILE="$BATCH_DIR" \
    RCE_OUT_DIR="$BATCH_OUT" \
    RCE_STMT_TIMEOUT_MS="$STMT_TIMEOUT_MS" \
    RCE_LOCK_TIMEOUT_MS="$LOCK_TIMEOUT_MS" \
    RCE_MAX_PLANS_PER_QUERY="$MAX_PLANS" \
    RCE_MAX_TIMEOUTS_PER_QUERY="$MAX_TO" \
    RCE_MAX_ERRORS_PER_QUERY="$MAX_ERR" \
    RCE_MAX_QUERY_WALL_MS="$MAX_WALL_MS" \
    RCE_INCLUDE_PREFIX="" \
    RCE_EXCLUDE_PREFIX="" \
    RCE_SHUFFLE=0 \
    RCE_STOP_AFTER_OK="$STOP_AFTER_OK" \
    python3 collect_exec_latencies.py > "$LOG_FILE" 2>&1

  echo "✅ Done Batch #$BATCH_IDX → log: $LOG_FILE"
  START=$(( END + 1 ))
done

# ==== MERGE RESULTS ====
MERGED="$OUT_ROOT/latency_results.json"
python3 - <<'PY'
import json, glob, os, sys
root = "execution_data/results_q1_reindexed"
parts = sorted(glob.glob(root + "_batch_*/latency_results.json"))
out = {}
for fp in parts:
    try:
        d = json.load(open(fp))
        out.update(d)
    except Exception as e:
        print("⚠️  skip", fp, e)
os.makedirs(root, exist_ok=True)
json.dump(out, open(f"{root}/latency_results.json","w"), indent=2)
print("✅ merged:", len(parts), "files →", f"{root}/latency_results.json", "| queries:", len(out))
PY


echo "🎉 All done."
