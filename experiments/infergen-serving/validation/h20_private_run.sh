#!/usr/bin/env bash
# Historical filename; accepts H20 and H100/H800 80 GB. Requires an assigned GPU UUID, pinned
# private InferGen git checkout, verified checkpoint and previously unused data dir.
set -euo pipefail
: "${GPU_UUID:?set assigned free UUID}" "${CHECKPOINT:?set verified snapshot path}" "${INFERGEN_REPO:?set private git checkout}" "${VALIDATION_DIR:?set new absolute /data path}"
[[ "$GPU_UUID" =~ ^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$ ]] || { echo 'Expected exactly one full physical GPU UUID'; exit 2; }
[[ "$VALIDATION_DIR" == /data/* && ! -e "$VALIDATION_DIR" ]] || exit 2
mkdir -m 700 "$VALIDATION_DIR"; wd=$(realpath "$VALIDATION_DIR"); here=$(cd "$(dirname "$0")" && pwd); pkg=$(dirname "$here")
base=vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
image=fl-infergen-minicpm5:validation-$(date +%s)-$$; name=fl-infergen-http-$$; owned=''; ownimg=''
trap 'if [[ -n "$owned" ]]; then docker logs "$owned" >"$wd/last-service.log" 2>&1 || :; docker rm -f "$owned" >/dev/null || :; fi; if [[ -n "$ownimg" ]]; then docker image rm "$image" >/dev/null || :; fi; nvidia-smi -i "$GPU_UUID" --query-gpu=name,memory.used,utilization.gpu --format=csv >"$wd/cleanup.log"' EXIT
[[ "$(git -C "$INFERGEN_REPO" rev-parse HEAD)" == 0b5f4edb284b2190dfa48a65768ed8412591687e ]]
docker image inspect "$base" --format '{{.Id}} {{.RepoDigests}}' >"$wd/base.log"
[[ -d "$CHECKPOINT" && -f "$CHECKPOINT/config.json" ]]
nvsmi() { nvidia-smi -i "$GPU_UUID" "$@"; }
nvsmi --query-gpu=name,compute_cap,memory.total,memory.used,driver_version,utilization.gpu,mig.mode.current --format=csv >"$wd/hardware.csv"
idle() {
  local used util pids
  for ((sample=0; sample<2; sample++)); do
    used=$(nvsmi --query-gpu=memory.used --format=csv,noheader,nounits) || return 1
    util=$(nvsmi --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 1
    pids=$(nvsmi --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
    if [[ ! $used =~ ^[0-9]+$ || ! $util =~ ^0$ || -n $pids ]] || (( used > 1024 )); then
      echo 'Assigned GPU not idle or status unknown; stopping.' >&2; return 1
    fi
    if (( sample == 0 )); then sleep 1; fi
  done
}
mig=$(nvsmi --query-gpu=mig.mode.current --format=csv,noheader)
[[ "$mig" == Disabled || "$mig" == '[N/A]' ]] || { echo 'Full GPU required; unknown or enabled MIG'; exit 1; }
idle
# A reported driver version alone cannot establish compatibility with this
# toolkit/container. Run an actual BF16 CUDA kernel using the exact base image.
docker run --rm -i --network none --gpus "device=$GPU_UUID" --entrypoint python3 "$base" - >"$wd/cuda-probe.log" 2>&1 <<'PY'
import json
import re
import torch

if torch.cuda.device_count() != 1:
    raise SystemExit('Expected one visible GPU')
props = torch.cuda.get_device_properties(0)
gib = props.total_memory / 2**30
print(json.dumps(dict(name=props.name, memory_gib=gib, sm=[props.major, props.minor],
                      torch=torch.__version__, cuda=torch.version.cuda)), flush=True)
if not (re.search(r'\bH(?:20|100|800)\b', props.name) and
        (props.major, props.minor) == (9, 0) and gib >= 75 and
        torch.version.cuda == '13.2' and torch.cuda.is_bf16_supported(including_emulation=False)):
    raise SystemExit('Unsupported GPU or CUDA build; expected full Hopper H20 or H100/H800 80GB-class')
x = torch.ones((128, 128), device='cuda', dtype=torch.bfloat16)
if not (x @ x).eq(128).all().item():
    raise SystemExit('CUDA BF16 result mismatch')
torch.cuda.synchronize()
print('CUDA_BF16_PROBE_OK')
PY
function collect() {
  local arm=$1; shift
  idle
  local cid
  cid=$(docker run -d --name "$name-$arm" --network none --shm-size 8g --gpus "device=$GPU_UUID" -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -v "$CHECKPOINT:/model:ro" -v "$here/http_golden.py:/client.py:ro" -v "$wd:/evidence" "$@")
  owned=$cid
  local ready=''
  for ((i=0; i<180; i++)); do
    [[ "$(docker inspect -f '{{.State.Running}}' "$cid")" == true ]] || break
    if docker exec "$cid" curl -fsS --max-time 3 http://127.0.0.1:8000/health >/dev/null 2>&1; then ready=1; break; fi
    sleep 5
  done
  [[ -n "$ready" ]] || { echo "$arm failed health"; return 1; }
  docker exec "$cid" python3 /client.py --output "/evidence/$arm.json"
  docker logs "$cid" >"$wd/$arm.log" 2>&1
  docker rm -f "$cid" >/dev/null; owned=''
}
collect native -e VLLM_PLUGINS= --entrypoint vllm "$base" serve /model --served-model-name minicpm5 --port 8000 --tokenizer /model --tensor-parallel-size 1 --dtype bfloat16 --enforce-eager --max-model-len 4096 --max-num-seqs 4 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.85 --no-enable-prefix-caching --enable-chunked-prefill --generation-config vllm --seed 0
(cd "$pkg" && bash build.sh "$INFERGEN_REPO" "$image") >"$wd/build.log" 2>&1; ownimg=1
docker image inspect "$image" --format '{{.Id}} {{.Size}}' >"$wd/generated-image.log"
collect generated "$image"
status=0
python3 "$here/worker_proof.py" "$wd/generated.log" "$wd/worker-proof.json" || status=1
python3 "$here/http_golden.py" --compare "$wd/native.json" "$wd/generated.json" --output "$wd/comparison.json" || status=1
exit "$status"
