#!/usr/bin/env bash
# Run from the PACE root. Supply the v2 devkit and a v2 NavTest cache.
set -euo pipefail
: "${NAVSIM_ROOT:?Set NAVSIM_ROOT to the NAVSIM v2 checkout}"
: "${METADATA:?Set METADATA to the output of pace v2 prepare}"
: "${IMAGES:?Set IMAGES to the original test sensor blobs}"
: "${METRICS:?Set METRICS to the v2 metric cache directory}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$NAVSIM_ROOT${PYTHONPATH:+:$PYTHONPATH}"
output="${OUT:-outputs/v2}"
workers="${WORKERS:-8}"
IFS=, read -ra cards <<< "${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
mkdir -p "$(dirname "$output")"
mkdir "$output" || { echo "Choose a fresh OUT directory." >&2; exit 1; }
pace=(python -u -m vjepa_navsim v2)
python -m vjepa_navsim weights v2 --weights "${WEIGHTS:-weights}"
pids=()
for rank in "${!cards[@]}"; do
    CUDA_VISIBLE_DEVICES="${cards[$rank]}" "${pace[@]}" infer \
        --metadata "$METADATA" --images "$IMAGES" --weights "${WEIGHTS:-weights}" \
        --rank "$rank" --world-size "${#cards[@]}" --output "$output/proposals" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if (( rc )); then exit 1; fi
export CUDA_VISIBLE_DEVICES=""
prediction="$output/causal.npz"
"${pace[@]}" select --metadata "$METADATA" --proposals "$output/proposals" \
    --navsim-root "$NAVSIM_ROOT" --workers "$workers" --output "$prediction"
"${pace[@]}" evaluate --predictions "$prediction" --metric-index "$METRICS" \
    --navsim-root "$NAVSIM_ROOT" --workers "$workers" --output "$output/causal.csv"
"${pace[@]}" verify "$prediction"
