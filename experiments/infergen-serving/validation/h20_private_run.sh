#!/usr/bin/env bash
# Local-H20 validation only. Requires an explicitly assigned idle GPU UUID, pinned
# private InferGen git checkout, verified checkpoint and previously unused data dir.
set -euo pipefail
: "${GPU_UUID:?set assigned free UUID}" "${CHECKPOINT:?set verified snapshot path}" "${INFERGEN_REPO:?set private git checkout}" "${VALIDATION_DIR:?set new absolute /data path}"
[[ "$VALIDATION_DIR" == /data/* && ! -e "$VALIDATION_DIR" ]] || exit 2
mkdir -m 700 "$VALIDATION_DIR"; wd=$(realpath "$VALIDATION_DIR"); here=$(cd "$(dirname "$0")" && pwd); pkg=$(dirname "$here")
base=vllm/vllm-openai@sha256:626d4b152473e627bf5e90e91e4e37a654e9e3701c27926e89acec55a6cc3c56
image=fl-infergen-minicpm5:validation-$(date +%s)-$$; name=fl-infergen-http-$$; owned=''; ownimg=''
trap 'if [[ -n "$owned" ]]; then docker logs "$owned" >"$wd/last-service.log" 2>&1 || :; docker rm -f "$owned" >/dev/null || :; fi; if [[ -n "$ownimg" ]]; then docker image rm "$image" >/dev/null || :; fi; nvidia-smi -i "$GPU_UUID" --query-gpu=uuid,memory.used,utilization.gpu --format=csv >"$wd/cleanup.log"' EXIT
[[ "$(git -C "$INFERGEN_REPO" rev-parse HEAD)" == 0b5f4edb284b2190dfa48a65768ed8412591687e ]]
docker image inspect "$base" --format '{{.Id}} {{.RepoDigests}}' >"$wd/base.log"
[[ -d "$CHECKPOINT" && -f "$CHECKPOINT/config.json" ]]
function collect() {
  local arm=$1; shift
  [[ "$(nvidia-smi -i "$GPU_UUID" --query-gpu=memory.used --format=csv,noheader,nounits)" == 0 ]] || { echo 'GPU is not idle'; exit 1; }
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
