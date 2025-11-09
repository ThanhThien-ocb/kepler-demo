#!/usr/bin/env bash
# Loop chạy collector nhiều lần cho tới khi có đủ 20 query mới
# Mỗi query chỉ lấy tối đa 40 plan (RCE_MAX_PLANS_PER_QUERY=40)
# Resume-safe, không ghi đè kết quả cũ

# ====== cấu hình nhanh ======
OUT_DIR="execution_data/results_q1_reindexed"
OUT_FILE="$OUT_DIR/latency_results.json"
CAND_DIR="execution_data/candidate_plans"
PREFIX="q1_"             # chỉ chạy query bắt đầu bằng q1_
TARGET_NEW=10            # số query mới muốn thêm
BATCH_LIMIT=10           # số query xử lý mỗi vòng
MAX_ROUNDS=30            # tối đa bao nhiêu vòng

# ====== Collector options ======
export RCE_CAND_FILE="$CAND_DIR"
export RCE_OUT_DIR="$OUT_DIR"
export RCE_INCLUDE_PREFIX="$PREFIX"
export RCE_STMT_TIMEOUT_MS=30000
export RCE_LOCK_TIMEOUT_MS=2000
export RCE_MAX_PLANS_PER_QUERY=40
export RCE_MAX_TIMEOUTS_PER_QUERY=6
export RCE_MAX_QUERY_WALL_MS=900000
export RCE_STOP_AFTER_OK=30           # 0 = không dừng sớm, lấy đủ plan
export RCE_SHUFFLE=0                 # 0 = giữ thứ tự ổn định

# ====== kiểm tra jq ======
if ! command -v jq >/dev/null 2>&1; then
  echo "❌ jq chưa cài. Cài nhanh: sudo apt-get update && sudo apt-get install -y jq"
  exit 1
fi

mkdir -p "$OUT_DIR"

# Đếm số query đã hoàn thành trước đó
if [[ -f "$OUT_FILE" ]]; then
  before=$(jq 'keys|length' "$OUT_FILE" 2>/dev/null || echo 0)
else
  before=0
fi

echo "▶ Bắt đầu. Trước khi chạy có $before query đã hoàn thành trong: $OUT_FILE"
added=0

# ====== vòng lặp chính ======
for round in $(seq 1 "$MAX_ROUNDS"); do
  echo "---- vòng $round/$MAX_ROUNDS ----"
  # chạy collector (resume tự skip query đã xong)
  python3 collect_exec_latencies.py --limit "$BATCH_LIMIT" || {
    echo "⚠️ collector lỗi (vòng $round), tiếp tục vòng sau..."
  }

  # đếm lại
  if [[ -f "$OUT_FILE" ]]; then
    after=$(jq 'keys|length' "$OUT_FILE" 2>/dev/null || echo 0)
  else
    after=0
  fi

  added=$((after - before))
  echo "➡️  Lũy kế mới thêm: $added / mục tiêu: $TARGET_NEW (tổng: $after)"

  # đủ target -> thoát
  if (( added >= TARGET_NEW )); then
    echo "✅ Hoàn tất: đã thêm đủ $TARGET_NEW query mới."
    exit 0
  fi

  # nếu không có gì mới, nghỉ 5s để tránh spam
  if (( after == before )); then
    echo "… chưa thêm query mới; nghỉ 5s rồi chạy tiếp"
    sleep 5
  fi
done

echo "⏹ Dừng: đạt tối đa $MAX_ROUNDS vòng mà chưa đủ $TARGET_NEW. (đã thêm $added)"
exit 0
