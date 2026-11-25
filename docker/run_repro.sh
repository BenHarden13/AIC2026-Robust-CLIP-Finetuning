#!/usr/bin/env bash
# 在宿主机一键复现。数据/模型/代码全部从宿主机挂载，镜像内不含。
#
#   bash deploy/docker/run_repro.sh <交付包目录> <官方test.zip> [输出目录]
#   CPU_ONLY=1 bash ...            # 无 GPU 时退化为 CPU（很慢，仅用于验证链路）
#
# 示例：
#   bash docker/run_repro.sh \
#     /path/to/delivery_pkg \
#     /data/test.zip \
#     /data/repro-out
set -euo pipefail

PKG="${1:?用法: bash run_repro.sh <交付包目录> <官方test.zip> [输出目录]}"
TEST="${2:?缺少官方 test.zip 路径}"
OUT="${3:-$(pwd)/repro-out}"
TAG="${TAG:-aic-sf26-repro:torch2.6.0-cu118}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

[[ -d "$PKG" ]] || { echo "交付包目录不存在: $PKG"; exit 2; }
[[ -f "$TEST" ]] || { echo "test.zip 不存在: $TEST"; exit 2; }
mkdir -p "$OUT"
PKG="$(cd "$PKG" && pwd -P)"
TEST="$(cd "$(dirname "$TEST")" && pwd -P)/$(basename "$TEST")"
OUT="$(cd "$OUT" && pwd -P)"
[[ -f "$HERE/check_reproduction.py" ]] || { echo "缺少配套 check_reproduction.py"; exit 2; }

GPU_ARGS=(--gpus all)
DEVICE=cuda
if [[ "${CPU_ONLY:-0}" == "1" ]]; then
  GPU_ARGS=()
  DEVICE=cpu
fi

echo "== 交付包 : $PKG  (只读挂载到 /work)"
echo "== test.zip: $TEST (只读挂载到 /data/test.zip)"
echo "== 输出    : $OUT   (可写挂载到 /out)"
echo "== 镜像    : $TAG  device=$DEVICE"

docker run --rm --pull=never --network none --read-only \
  ${GPU_ARGS[@]+"${GPU_ARGS[@]}"} \
  --shm-size=2g \
  --tmpfs /tmp:rw,size=1g \
  -e CUDA_CACHE_PATH=/tmp/nv-cache \
  -e DEVICE="$DEVICE" \
  -e WORKERS="${WORKERS:-8}" \
  -e BATCH="${BATCH:-48}" \
  -e SMOKE="${SMOKE:-0}" \
  -v "$PKG":/work:ro \
  -v "$TEST":/data/test.zip:ro \
  -v "$OUT":/out \
  -v "$HERE/verify_in_container.sh":/opt/verify.sh:ro \
  -v "$HERE/check_reproduction.py":/opt/check_reproduction.py:ro \
  "$TAG" bash /opt/verify.sh
