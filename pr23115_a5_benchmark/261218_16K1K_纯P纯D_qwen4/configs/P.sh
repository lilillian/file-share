#!/usr/bin/env bash
set -eo pipefail
export TZ=Asia/Shanghai
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
role=${1:?bash P.sh on / off}
case "$role" in
  on)  export P_PREFIX_CACHE=1 P_PREFIX_FLAG=--enable-prefix-caching ;;
  off) export P_PREFIX_CACHE=0 P_PREFIX_FLAG=--no-enable-prefix-caching ;;
  *) echo "用法: bash P.sh off 或 bash P.sh on" >&2; exit 2 ;;
esac
z="$(cd -- "$(dirname -- "$0")" && pwd -P)"
export RUN_TIMESTAMP="qwen4-$role-$(date +%Y%m%d-%H%M%S)-$$"
export PYTHONPATH="$z/client:${PYTHONPATH:-}"
export VLLM_CACHE_ROOT="/mnt/share/z00937753/qwen4_pr23115_a5_pd/cache/qwen4-$role"
mkdir -p "$z/services/$RUN_TIMESTAMP" "$VLLM_CACHE_ROOT"
cd "$z/services/$RUN_TIMESTAMP"
echo "$$" >pid
ln -sfn "$PWD" "$z/services/$role"
exec >service.log 2>&1

export VLLM_SERVER_DEV_MODE=1
export CANN_ENV=/usr/local/Ascend/cann/set_env.sh
source "$CANN_ENV"
export ASCEND_TOOLKIT_LATEST_HOME="$ASCEND_HOME_PATH"
vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
test -r "$vendor/op_api/lib/libcust_opapi.so"
export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export LD_LIBRARY_PATH="$vendor/op_api/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
unset vendor

source "$ASCEND_HOME_PATH/share/info/ascendnpu-ir/bin/set_env.sh"
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export ASCEND_RT_VISIBLE_DEVICES=2
# export VLLM_KV_CACHE_LAYOUT=BLHNC (0.35rc+PR23115 requires LBNHC/LBHNC)
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_HOST_IP=195.121.25.9 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_ENGINE_READY_TIMEOUT_S=2400
export LD_LIBRARY_PATH="$(python3 -c 'import mooncake;print(next(iter(mooncake.__path__)))'):${LD_LIBRARY_PATH:-}"
exec vllm serve /mnt/share/weight/Qwen4-35B-A3B-W4A8C8-20261214 \
  --host 0.0.0.0 \
  --port 8111 \
  --master-port 29612 \
  --served-model-name Qwen4-35B-A3B-W4A8C8-PLE-MXFP8 \
  --tokenizer-mode qwen4 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen4 \
  --reasoning-parser qwen4 \
  --tensor-parallel-size 1 \
  --quantization ascend \
  --kv-cache-dtype mxfp8 \
  --block-size 1280 \
  --dtype bfloat16 \
  --trust-remote-code \
  --override-generation-config '{"max_new_tokens":133120}' \
  --mamba-ssm-cache-dtype bfloat16 \
  --max-model-len 143360 \
  --max-num-seqs 128 \
  --max-num-batched-tokens 8192 \
  --gpu-memory-utilization 0.9 \
  --engram-config '{"cpu_offload":true}' \
  --enforce-eager \
  "$P_PREFIX_FLAG" \
  --kv-transfer-config '{"kv_connector": "MooncakeConnectorV2", "kv_role": "kv_producer", "kv_port": 32000, "kv_connector_extra_config": {"ascend_local_comm_res_path": "/mnt/share/z00937753/qwen4_pr23115_a5_pd/1218/run-20261218-1710/qwen4/hixlep", "prefill": {"dp_size": 1, "tp_size": 1, "pp_size": 1}, "decode": {"dp_size": 1, "tp_size": 1, "pp_size": 1}}}' \
  --use-replayssm \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --profiler-config '{"profiler": "torch", "torch_profiler_dir": "'"$z"'/profiling/'"$RUN_TIMESTAMP"'/producer", "torch_profiler_with_stack": false}'
