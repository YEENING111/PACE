#!/usr/bin/env bash
# Run from the repository root in a NAVSIM v1 and PyTorch environment.
set -euo pipefail
: "${METADATA:?Set METADATA to the prepared NPZ}"
: "${IMAGES:?Set IMAGES to the sensor blob or flat JPEG directory}"
: "${METRICS:?Set METRICS to the v1 cache directory or trusted index}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
weights="${WEIGHTS:-weights}"
model="${MODEL:-vjepa}"
case "$model" in
    vjepa) module=vjepa_navsim.infer; output="${OUT:-outputs/run}" ;;
    dino) module=vjepa_navsim.dino_infer; output="${OUT:-outputs/dino}" ;;
    *) echo "Set MODEL to vjepa or dino." >&2; exit 2 ;;
esac
mkdir -p "$output"
if [[ -e "$output/predictions.npz" || -e "$output/scores.csv" ]]; then
    echo "Use a fresh OUT directory to preserve existing results." >&2
    exit 1
fi
IFS=, read -ra cards <<< "${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"
pids=()
shards=()
for rank in "${!cards[@]}"; do
    part="$output/part-$rank.npz"
    shards+=("$part")
    CUDA_VISIBLE_DEVICES="${cards[$rank]}" python -u -m "$module" \
        --metadata "$METADATA" --images "$IMAGES" --weights "$weights" \
        --rank "$rank" --world-size "${#cards[@]}" --output "$part" &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do
    wait "$pid" || rc=1
done
if (( rc )); then exit 1; fi
python -c 'from vjepa_navsim.infer import merge; merge()' \
    "${shards[@]}" --output "$output/predictions.npz"
opts=()
if [[ -n "${NAVSIM_ROOT:-}" ]]; then opts+=(--navsim-root "$NAVSIM_ROOT"); fi
CUDA_VISIBLE_DEVICES="" python -u -m vjepa_navsim.evaluate \
    --predictions "$output/predictions.npz" --metric-index "$METRICS" \
    --workers "${WORKERS:-8}" "${opts[@]}" --output "$output/scores.csv"
python tools/check_result.py --model "$model" --predictions "$output/predictions.npz" --scores "$output/scores.csv"
