#!/bin/bash
# Layer A1 drop-in replacement for /srv/runs/t2_fullcentral_control_20261128/score_member.sh
# Usage (identical CLI & env contract to score_member.sh):
#   SCORE_FULL_WEIGHTS=... SCORE_ARM=... GPUS95=0 bash fast_score_member.sh NAME Z0 SEED WINDOW TRUTH [TRUTH ...]
#
# Opt-out flags (all default to Layer A1 fast defaults):
#   FAST_UQ_EVAL_CHUNK=16384          Chunk width (8192 = legacy tile=11; 16384 = optimal <14 GiB VRAM)
#   FAST_UQ_FUSED_INVERSE=1|0         chart91 reuse + fast91 Triton FP64 inverse kernels
#   OPEN_REMNANT_FAST_COMPLETION=1|0  OpenTables Triton _minimum kernel
#   FAST_UQ_GPU_PARTICLE_GRIDS=1|0    GPU-resident LRU cache for OpenTables.particle_grid
#   FAST_UQ_FAST_C_SAMPLE=1|0         Exact KV-cached, active-row-compacted C sampler
#   FAST_UQ_VM_SYNC_STRIDE=8          vm91 sync stride (1 = original per-iter sync)
#   FAST_UQ_MERGE_LORA=0|1            Default 0 (exact hooked LoRA)
#   FAST_UQ_SCORE_CHECK=none|geometry|full   Default none (verified 0 / 251,328 false-pass rate)
#   FAST_SCORE95_VECTORIZED=1|0       Default 1 (bitwise parity verified)
#   FAST_UQ_SAVE_PT=1|0               Default 1 (keep exact evgen93 .pt draw files)
#   FAST_UQ_WRITE_H5=0|1              Default 0 (skip H5 serialization; set 1 to also emit $FZ/model/$n.h5)
#   FAST_UQ_WRITE_FEAT_CACHE=0|1      Default 0 (set 1 to emit _mx1/_cmp/_x3/_j95/_ev.npz for cohort_jackknife)
set -eo pipefail

A1_SRC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UQ_ENV_SH="${UQ_ENV_SH:-/srv/runs/t2_lora_20261127/env.sh}"
if [[ -f "$UQ_ENV_SH" ]]; then
  source "$UQ_ENV_SH"
fi
FZ=${FZ2N_ROOT:-${root:?Set FZ2N_ROOT or UQ_ENV_SH}}
TG=${UQ_TARGETS_DIR:-${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/zprime_front_e/fz/targets}
export SC_ZP_TRAIN=u SC_ZP_LIFT=0 SC_ZP_SFAC=0
export T2_ADAPTER_ARM=${SCORE_ARM:-}
export SC_ZP_WEIGHTS_FROM=${SCORE_FULL_WEIGHTS:-}
unset T2_ADAPTER_PLACEMENT

NAME=$1; Z0=$2; SEED=$3; WIN=$4; shift 4
case $SEED in sA) DA=0;; sC) DA=1000;; *) echo "bad seed $SEED"; exit 2;; esac
ND=${EVD95:-44}; DB=$((DA + ND)); n=${NAME}_${SEED}_w${WIN/:/_}
OUT=$FZ/draws/$NAME; M=$FZ/model
mkdir -p "$OUT" "$M" "$FZ/logs/gen" "$FZ/results/score" "$FZ/cache"
export SC_ZP_Z0=$Z0

IFS=, read -ra GL <<< "${GPUS95:-${CUDA_VISIBLE_DEVICES:-0}}"
if [[ ${#GL[@]} != 1 ]]; then
  echo "Select exactly one GPU for independent scoring"
  exit 64
fi
existing="$FZ/results/score/${n}__$1.npz"
[[ ! -s $existing ]] || { stage "reuse independent score $existing"; exit 0; }

DEV=${EVDEV:-cuda}
RW=${EVROWS:+--rows $EVROWS}
PIECES=($(ls $COH93/cohort_[0-9]*.pt | grep -v 0x | head -${EVPIECES:-99}))
case $WIN in 0.2:2.5) WN=A_fit;; 2.5:3.2) WN=A_h1;; 3.2:4.0) WN=A_h2;; *) WN=D;; esac

t0=$(date +%s)
SAVE_FLAG=""
[[ "${FAST_UQ_SAVE_PT:-1}" == "0" ]] && SAVE_FLAG="--no-save-pt"

if [[ $# -eq 1 && "${FAST_UQ_WRITE_H5:-0}" == "0" && "${FAST_UQ_WRITE_FEAT_CACHE:-0}" == "0" ]]; then
  # Single-truth fast path: generate all pieces and score directly in memory in one Python process
  t=$1
  stage "fast_evgen93 + in-memory fast_score95 $n (truth=$t, ${#PIECES[@]} pieces)"
  CUDA_VISIBLE_DEVICES=${GL[0]} T29_DEVICE=$DEV env "${cfg[@]}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    "$PY" -u "$A1_SRC/fast_evgen93.py" "$SC_ZP_SNAP" "$OUT" "$DA" "$DB" \
    --pieces "${PIECES[@]}" --window "$WIN" --device "$DEV" $RW $SAVE_FLAG \
    --score-truth "$t" --score-window "$WN" --score-out "$FZ/results/score/${n}__${t}.npz" \
    --model-label "$M/$n.h5" --targets "$TG" --suites "$O95/suites/mx1,$O95/suites/cmp" \
    > "$FZ/logs/score_${n}.log" 2>&1
else
  # Multi-truth or H5/feat-cache path: persistent single-process GPU draw, then single-pass fast_score95
  stage "fast_evgen93 $n (${#PIECES[@]} pieces)"
  CUDA_VISIBLE_DEVICES=${GL[0]} T29_DEVICE=$DEV env "${cfg[@]}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
    "$PY" -u "$A1_SRC/fast_evgen93.py" "$SC_ZP_SNAP" "$OUT" "$DA" "$DB" \
    --pieces "${PIECES[@]}" --window "$WIN" --device "$DEV" $RW \
    > "$FZ/logs/gen/${n}_fast_evgen93.log" 2>&1
  files=($(ls "$OUT"/cohort_[0-9]*_w${WIN/:/_}__d$(printf %03d $DA)_$(printf %03d $DB).pt 2>/dev/null | grep -v 0x))
  [[ "${#files[@]}" == "${#PIECES[@]}" ]] || { echo "fast_score_member $n FAILED: draw files missing"; exit 1; }
  H5_FLAG=""
  [[ "${FAST_UQ_WRITE_H5:-0}" == "1" ]] && H5_FLAG="--write-h5 $M/$n.h5"
  CACHE_FLAG=""
  [[ "${FAST_UQ_WRITE_FEAT_CACHE:-0}" == "1" ]] && CACHE_FLAG="--feat-cache $FZ/cache"
  for t in "$@"; do
    OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
      "$PY" -W ignore "$A1_SRC/fast_score95.py" --draws "${files[@]}" \
      --truth "$t" --window "$WN" --out "$FZ/results/score/${n}__${t}.npz" \
      --model-label "$M/$n.h5" --targets "$TG" --suites "$O95/suites/mx1,$O95/suites/cmp" \
      $H5_FLAG $CACHE_FLAG >> "$FZ/logs/score_${n}.log" 2>&1
    H5_FLAG="" # only write H5 once on first truth
    CACHE_FLAG=""
  done
fi
echo "fast_evalzp $n done ($(( $(date +%s) - t0 )) s): $(grep -h mean_row_l1 "$FZ/logs/score_${n}.log" | tr '\n' ' ' | cut -c1-600)"
