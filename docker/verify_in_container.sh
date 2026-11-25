#!/usr/bin/env bash
# 在容器内执行：包完整性 → 全量推理 → 对账。
# 由 run_repro.sh 挂载到 /opt/verify.sh 调用；也可手动 docker run 时复用。
set -euo pipefail

DEVICE="${DEVICE:-cuda}"
WORKERS="${WORKERS:-8}"
PKG="${PKG:-/work}"
TEST_ZIP="${TEST_ZIP:-/data/test.zip}"
OUT="${OUT:-/out}"
BATCH="${BATCH:-48}"
SMOKE="${SMOKE:-0}"

echo "== [1/3] 交付包完整性（SHA256SUMS.json 全量比对） =="
python "$PKG/check_package.py"

INFER_ARGS=(--batch "$BATCH")
CHECK_ARGS=()
if [[ "$SMOKE" == "1" ]]; then
  INFER_ARGS+=(--smoke)
  CHECK_ARGS+=(--smoke)
  echo "== [2/3] 32 图预检（23 个视图条目 + zoom + 图传播 + Sinkhorn） =="
else
  echo "== [2/3] 全量推理（49,857 张，23 个视图条目 + zoom + 图传播 + Sinkhorn） =="
fi
python "$PKG/infer.py" \
  --test-zip "$TEST_ZIP" \
  --output "$OUT/predict" \
  --device "$DEVICE" \
  --workers "$WORKERS" "${INFER_ARGS[@]}"

echo "== [3/3] 与记录提交对账 =="
python /opt/check_reproduction.py --report "$OUT/predict/reproduction_check.json" \
  --package "$PKG" "${CHECK_ARGS[@]}"
