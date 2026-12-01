#!/usr/bin/env bash
# 演示暂停协调全流程（与 /docs 中手动操作等价）：
#   1) 申请暂停（跨组推进）-> 各 rank 按目标回报 -> 可写检查点
#   2) 上限受阻：整批不给暂停目标
#   3) 越界作废：有人越过目标 -> 本批作废 -> 重新申请 -> 旧报告不计 -> 重新回报
# 用法: ./examples/run_pause_demo.sh [BASE_URL]   （默认 http://localhost:8000）
set -euo pipefail

BASE="${1:-http://localhost:8000}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

req() {  # req <path> <curl-args...>
  local path="$1"; shift
  curl -sS -X POST "$BASE$path" -H 'Content-Type: application/json' "$@"
}
jqpy() { python3 -m json.tool --no-ensure-ascii; }

echo "=== 1. 申请暂停（跨组推进：rank0 的 G1 在途，连带 G2 先收尾） ==="
RESP=$(req /pause/request --data @"$HERE/pause_01_cross_group.json")
echo "$RESP" | jqpy
BATCH=$(echo "$RESP" | python3 -c "import sys, json; print(json.load(sys.stdin)['batch_id'])")

echo "=== 2. 各 rank 凭批次号 $BATCH 回报停稳位置（目标：rank0->1, rank1->2, rank2->1） ==="
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 0, \"position\": 1}" | jqpy
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 1, \"position\": 2}" | jqpy
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 2, \"position\": 1}" | jqpy

echo "=== 3. 状态：全部恰好停在目标 => checkpoint_ready=true ==="
curl -sS "$BASE/pause/status" | jqpy

echo "=== 4. 上限受阻（rank2 max_total=0）：整批不给目标 ==="
req /pause/request --data @"$HERE/pause_02_limit_exceeded.json" | jqpy

echo "=== 5. 越界作废：重新申请后 rank1 越过目标 ==="
RESP=$(req /pause/request --data @"$HERE/pause_01_cross_group.json")
BATCH=$(echo "$RESP" | python3 -c "import sys, json; print(json.load(sys.stdin)['batch_id'])")
echo "新批次号: $BATCH"
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 0, \"position\": 1}" | jqpy
echo "--- rank1 报告 3（目标为 2，越界） => 本批作废 ---"
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 1, \"position\": 3}" | jqpy
echo "--- 作废批次上的旧报告不计（应 409） ---"
req /pause/report --data "{\"batch_id\": $BATCH, \"rank\": 2, \"position\": 1}" | jqpy || true

echo "=== 6. 重新申请 => 新批次；旧批次号的报告不计 ==="
RESP=$(req /pause/request --data @"$HERE/pause_01_cross_group.json")
NEW_BATCH=$(echo "$RESP" | python3 -c "import sys, json; print(json.load(sys.stdin)['batch_id'])")
echo "新批次号: $NEW_BATCH（旧批次 $BATCH 已作废）"
req /pause/report --data "{\"batch_id\": $NEW_BATCH, \"rank\": 0, \"position\": 1}" | jqpy
req /pause/report --data "{\"batch_id\": $NEW_BATCH, \"rank\": 1, \"position\": 2}" | jqpy
req /pause/report --data "{\"batch_id\": $NEW_BATCH, \"rank\": 2, \"position\": 1}" | jqpy

echo "=== 7. 最终状态 ==="
curl -sS "$BASE/pause/status" | jqpy
