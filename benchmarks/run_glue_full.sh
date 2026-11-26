#!/usr/bin/env bash
# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Full / subset GLUE accuracy runs, sharded over pinned core ranges.
# Linux only (nproc, taskset).
#
# K shards (default 8 on >=64 cores, else 4) run concurrently; shard i is pinned with taskset to cores
# [i*C, (i+1)*C) with C = nproc/K (8 on 64 cores, 6 on 24 cores) and JAX/XLA thread limits, and each runs the
# selected variants one after another. Models are processed in order RTE, MRPC, SST-2, MNLI; every
# batch is checkpointed (rerun the same command to resume). Afterwards the shards are merged.
#
#   MODE=FULL       full validation sets (RTE 277, SST-2 872, MRPC 408) and a stratified seeded
#                   1000-example MNLI-m sample (MODEL_MAX_SAMPLES=bert_base_mnli=1000; set it empty for
#                   all 9815) for VARIANTS=spline,sigma (+ the fp32 plaintext reference, always included)
#   MODE=SUBSET1000 stratified seeded 1000-example subset (MRPC: all 408) for all collapsing presets
#                   VARIANTS=wave,grotto,sigma,step,curl,shaft,poly (override with VARIANTS=...)
#   SMOKE=1         tiny end-to-end check: bert_tiny_sst2, 16 examples, 2 shards, spline variant (< 5 min)
#
# Env knobs: NUM_SHARDS, CORES_PER_SHARD, MODELS, VARIANTS, BATCH_SIZE (16), SEQ_LEN (128; SMOKE 64), SEED (0),
# MODEL_MAX_SAMPLES (model=n,... caps on top of MAX_SAMPLES), LENGTH_BUCKET (32: batches run in token-length
# order, each trimmed to the next multiple of 32 tokens; 0 pads every batch to SEQ_LEN),
# PER_LAYER_ALL (1: hidden-state error over every batch; the first batch alone is the shortest examples),
# CALIB_N (64), FSS_PRG / PRNG (passed to apply_variant, e.g. aes128), OUT_DIR,
# MERGED (output of the merge), PY. PRIX_PIN_CORES is passed through (and recorded per variant
# in _env by provenance); the shard's taskset range is the outer bound for the two parties.
#
# Examples:
#   SMOKE=1 bash benchmarks/run_glue_full.sh
#   MODE=FULL bash benchmarks/run_glue_full.sh
#   MODE=SUBSET1000 bash benchmarks/run_glue_full.sh
set -euo pipefail

cd "$(dirname "$0")/.."
ROOT=$PWD
PY=${PY:-$ROOT/.venv/bin/python}
[ -x "$PY" ] || PY=${PY_FALLBACK:-python3}
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}

NPROC=$(nproc)
MODE=${MODE:-FULL}
SMOKE=${SMOKE:-0}
SEED=${SEED:-0}
BATCH_SIZE=${BATCH_SIZE:-16}
PER_LAYER_ALL=${PER_LAYER_ALL:-1}
LENGTH_BUCKET=${LENGTH_BUCKET:-32}
MODEL_MAX_SAMPLES=${MODEL_MAX_SAMPLES-}
CALIB_N=${CALIB_N:-64}
SLUG=$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.cpu_slug())")

if [ "$SMOKE" = "1" ]; then
  NUM_SHARDS=${NUM_SHARDS:-2}
  MODELS=${MODELS:-bert_tiny_sst2}
  SEQ_LEN=${SEQ_LEN:-64}
  VARIANTS=${VARIANTS:-spline}
  MAX_SAMPLES=${MAX_SAMPLES:-16}
  SAMPLE=stratified
  BATCH_SIZE=${BATCH_SIZE_SMOKE:-4}
  CALIB_N=${CALIB_N_SMOKE:-16}
  TAG=smoke
elif [ "$MODE" = "FULL" ]; then
  NUM_SHARDS=${NUM_SHARDS:-$(( NPROC >= 64 ? 8 : 4 ))}
  MODELS=${MODELS:-bert_base_rte,bert_base_mrpc,bert_base_sst2,bert_base_mnli}
  VARIANTS=${VARIANTS:-spline,sigma}
  SEQ_LEN=${SEQ_LEN:-128}
  MAX_SAMPLES=0
  MODEL_MAX_SAMPLES=${MODEL_MAX_SAMPLES-bert_base_mnli=1000}
  SAMPLE=stratified  # applies to the capped models only
  TAG=full
elif [ "$MODE" = "SUBSET1000" ]; then
  NUM_SHARDS=${NUM_SHARDS:-4}
  MODELS=${MODELS:-bert_base_rte,bert_base_mrpc,bert_base_sst2,bert_base_mnli}
  VARIANTS=${VARIANTS:-wave,grotto,sigma,step,curl,shaft,poly}
  SEQ_LEN=${SEQ_LEN:-128}
  MAX_SAMPLES=${MAX_SAMPLES:-1000}
  SAMPLE=stratified
  TAG=subset1000
else
  echo "MODE must be FULL or SUBSET1000 (or set SMOKE=1)" >&2; exit 2
fi
CORES_PER_SHARD=${CORES_PER_SHARD:-$(( NPROC / NUM_SHARDS ))}
[ "$CORES_PER_SHARD" -ge 2 ] || { echo "need >= 2 cores per shard (nproc=$NPROC, NUM_SHARDS=$NUM_SHARDS)" >&2; exit 2; }
if [ "$SMOKE" = "1" ]; then
  OUT_DIR=${OUT_DIR:-$ROOT/benchmarks/results/smoke/glue_${TAG}}
  MERGED=${MERGED:-$ROOT/benchmarks/results/smoke/glue_${TAG}_${SLUG}.json}
else
  OUT_DIR=${OUT_DIR:-$ROOT/benchmarks/results/glue_${TAG}}
  MERGED=${MERGED:-$ROOT/benchmarks/results/glue_${TAG}_${SLUG}.json}
fi
mkdir -p "$OUT_DIR"
LOG_DIR=$OUT_DIR/logs
mkdir -p "$LOG_DIR"

# Each shard gets CORES_PER_SHARD cores, i.e. ~CORES_PER_SHARD/2 per party.
THREADS_PER_PARTY=$(( CORES_PER_SHARD / 2 ))
XLA_SHARD_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=${THREADS_PER_PARTY}"

EXTRA=(--length-bucket "$LENGTH_BUCKET")
[ "$PER_LAYER_ALL" = "1" ] && EXTRA+=(--per-layer-all)
[ -n "${FSS_PRG:-}" ] && EXTRA+=(--fss-prg "$FSS_PRG")
[ -n "${PRNG:-}" ] && EXTRA+=(--prng "$PRNG")

echo "run_glue_full: mode=$([ "$SMOKE" = 1 ] && echo SMOKE || echo "$MODE") models=$MODELS variants=$VARIANTS" \
     "max_samples=$MAX_SAMPLES sample=$SAMPLE seed=$SEED shards=$NUM_SHARDS x ${CORES_PER_SHARD} cores" \
     "caps=${MODEL_MAX_SAMPLES:-none} bucket=$LENGTH_BUCKET" \
     "bs=$BATCH_SIZE seq=$SEQ_LEN calib=train/$CALIB_N PRIX_PIN_CORES=${PRIX_PIN_CORES:-unset} out=$OUT_DIR"
T_ALL=$(date +%s)
IFS=',' read -ra MODEL_LIST <<< "$MODELS"
for M in "${MODEL_LIST[@]}"; do
  # per-model cap from MODEL_MAX_SAMPLES (model=n,...), else MAX_SAMPLES
  MS=$MAX_SAMPLES
  for cap in ${MODEL_MAX_SAMPLES//,/ }; do
    [ "${cap%%=*}" = "$M" ] && MS=${cap#*=}
  done
  # build the per-model caches once (weights, tokenization, reference logits, calibration tokens)
  T0=$(date +%s)
  pids=()
  for (( i=0; i<NUM_SHARDS; i++ )); do
    LO=$(( i * CORES_PER_SHARD )); HI=$(( LO + CORES_PER_SHARD - 1 ))
    LOG=$LOG_DIR/${M}_shard${i}of${NUM_SHARDS}.log
    (
      export XLA_FLAGS="$XLA_SHARD_FLAGS${XLA_FLAGS:+ $XLA_FLAGS}"
      export OMP_NUM_THREADS=$THREADS_PER_PARTY MKL_NUM_THREADS=$THREADS_PER_PARTY
      export PRIX_GLUE_SHARD_CORES="$LO-$HI"
      exec taskset -c "$LO-$HI" "$PY" benchmarks/benchmark_glue.py --models "$M" --variants "$VARIANTS" \
        --max-samples "$MS" --sample "$SAMPLE" --seed "$SEED" --batch-size "$BATCH_SIZE" \
        --seq-len "$SEQ_LEN" --calib-n "$CALIB_N" \
        --shard-index "$i" --num-shards "$NUM_SHARDS" --out-dir "$OUT_DIR" ${EXTRA[@]+"${EXTRA[@]}"}
    ) > "$LOG" 2>&1 &
    pids+=($!)
    # let shard 0 create the shared per-model weight cache before the others start
    if [ "$i" = 0 ] && [ "$NUM_SHARDS" -gt 1 ]; then
      for _ in $(seq 1 600); do
        { [ -f "$ROOT/benchmarks/results/cache/glue/${M}_weights.npz" ] || [ "$M" = vit_b16 ]; } && break
        kill -0 "${pids[0]}" 2>/dev/null || break
        sleep 1
      done
    fi
  done
  fail=0
  for (( i=0; i<NUM_SHARDS; i++ )); do
    if ! wait "${pids[$i]}"; then
      echo "  shard $i of $M FAILED (see $LOG_DIR/${M}_shard${i}of${NUM_SHARDS}.log)" >&2; fail=1
    fi
  done
  echo "  $M: $(( $(date +%s) - T0 )) s"
  grep -h -E "^\s+\S+\s+(\[resumed\] )?(acc=|agree=|ERROR)" "$LOG_DIR/${M}_shard"*"of${NUM_SHARDS}.log" || true
  [ "$fail" = 0 ] || exit 1
done

"$PY" benchmarks/merge_glue_shards.py --in-dir "$OUT_DIR" --out "$MERGED"
echo "run_glue_full: total $(( $(date +%s) - T_ALL )) s -> $MERGED"
