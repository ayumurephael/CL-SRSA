#!/usr/bin/env bash
# Run from the verified release checkout. Each stage is independently repeatable.
set -euo pipefail
mode=${1:?use qa, profile, train, or resume}
commit=${2:?supply the verified Git commit}
[[ "$commit" =~ ^[0-9a-f]{40}$ ]]
here="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$here"
test "$(git rev-parse HEAD)" = "$commit"
test -z "$(git status --porcelain --untracked-files=no)"
: "${CORPUS:?Set CORPUS to the frozen pretraining data}"
: "${CL_RUN:?Set CL_RUN to the independent CL-SRSA experiment directory}"
export PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
accept="$CL_RUN/acceptance/$commit"
out="$CL_RUN/checkpoints/seed-17"
mkdir -p "$accept"
mapfile -t args < <(python3 -c 'import json; print(*json.load(open("launch/seed17.json"))["arguments"],sep="\n")')
test "${#args[@]}" -gt 30
case "$mode" in
qa)
    python3 -m pytest -q tests --basetemp "$accept/pytest-${BASHPID}"
    # CUDA-only tests are collected automatically on this machine.
    python3 -c 'import torch; assert torch.cuda.device_count()==6 and torch.cuda.is_bf16_supported()'
    printf '%s\n' "$commit" > "$accept/qa.passed"
    ;;
profile)
    test "$(cat "$accept/qa.passed")" = "$commit"
    test ! -f "$accept/acceptance.json"
    if [[ -s "$accept/updates.jsonl" ]]; then mv "$accept/updates.jsonl" "$accept/updates-$(date +%s).jsonl"; fi
    nvidia-smi --query-gpu=index,name,memory.total,memory.free,utilization.gpu --format=csv > "$accept/gpu-before.csv"
    exec python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m launch.benchmark_update --output "$accept" --dataset "$CORPUS" --commit "$commit"
    ;;
train|resume)
    test "$(cat "$accept/qa.passed")" = "$commit"
    WORLD_SIZE=6 python3 -m shifted_attention.train --print-plan "${args[@]}" > "$accept/formal-plan.json"
    python3 - "$accept" "$commit" "$CORPUS" <<'PY'
import hashlib,json,sys
from pathlib import Path
folder,commit,corpus=Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3])
record=json.loads((folder/"acceptance.json").read_bytes())
plan=json.loads((folder/"formal-plan.json").read_bytes())
recipe=json.loads(Path("launch/seed17.json").read_bytes())
assert record["passed"] and record["commit"]==commit and record["measured"]==36
assert record["plan"]==plan and record["stress_shape"]==[2048,128]
assert (plan["steps"],plan["global_batch"],plan["world_size"],plan["accumulation"])==(30000,24,6,4)
for split,sha in recipe["manifests"].items():
    with (corpus/split/"manifest.jsonl").open("rb") as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    assert h.hexdigest()==sha, split
PY
    mkdir -p "$out"
    if [[ "$mode" == resume ]]; then
        test -f "$out/latest.pt"
        test "$(cat "$out/source-commit")" = "$commit"
        args+=(--resume)
    else
        test ! -e "$out/run.json" && test ! -e "$out/latest.pt" || exit 1
        printf '%s\n' "$commit" > "$out/source-commit"
    fi
    exec flock -n "$out/.training.lock" python3 -m torch.distributed.run --standalone --nproc-per-node=6 -m shifted_attention.train --dataset "$CORPUS" --output "$out" "${args[@]}"
    ;;
*) echo "Expected qa, profile, train, or resume" >&2; exit 2 ;;
esac
