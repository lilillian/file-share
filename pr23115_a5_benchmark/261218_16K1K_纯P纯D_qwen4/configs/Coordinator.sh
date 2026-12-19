#!/usr/bin/env bash
set -eo pipefail
export TZ=Asia/Shanghai
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
role=coord
z="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export RUN_TIMESTAMP="qwen4-$role-$(date +%Y%m%d-%H%M%S)-$$"
export PYTHONPATH="$z/client:${PYTHONPATH:-}"
export VLLM_CACHE_ROOT="/mnt/share/z00937753/qwen4_pr23115_a5_pd/cache/qwen4-$role"
mkdir -p "$z/services/$RUN_TIMESTAMP" "$VLLM_CACHE_ROOT"
cd "$z/services/$RUN_TIMESTAMP"
echo "$$" >pid
ln -sfn "$PWD" "$z/services/$role"
exec >service.log 2>&1

exec python3 -m coord --host 195.121.25.9 --port 8110 --prefill 195.121.25.9:8111 --decode 195.121.25.9:8112 --dispatch-mode cpcd
