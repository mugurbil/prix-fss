#!/usr/bin/env bash
# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# Top-level runner for the paper's evaluation studies. Every stage writes
# results with per-variant provenance (benchmarks/provenance.py) and has a SMOKE mode (< 5 min)
# that exercises the same code path on tiny inputs.
# Runs under bash 3.2+ (macOS /bin/bash included); glue_full / glue_subset1000 need Linux.
#
#   bash benchmarks/run_studies.sh <stage> [<stage> ...]          # FULL runs (hours / days, see below)
#   DEVICE=cuda bash benchmarks/run_studies.sh fss_main pareto network fss_baselines throughput crypten
#   SMOKE=1 bash benchmarks/run_studies.sh all                     # every stage in SMOKE mode
#   SMOKE=1 bash benchmarks/run_studies.sh network                 # specific stage(s)
#
# Stages (FULL wall-time estimates on a 24-core Xeon @ 2.20 GHz, idle machine, AES PRG):
#   smoke            end-to-end sanity in $OUT/smoke: FSS bench + real-weights + make_tables      (~5 min)
#   fss_main         main FSS tables: all variants x {bert_base(L=128), bert_large, gpt2_64,
#                    gpt2_128}, primitives + sublayers, 10 repeats (--online-only on GPU/TPU)   (~5 h)
#   ablation         every variant in benchmarks/variants_ablation.py (spline ablations and
#                    controls, _prob truncation axis (FSS and non-FSS), curl comparison axis,
#                    paper settings) + their base presets on bert_base and bert_base_full,
#                    3 sessions x 5 repeats                                                     (~6 h)
#   pareto           resolution sweeps (benchmarks/variants_sweep.py: 2^r x each preset's table
#                    bins / pieces) of spline, grotto, fusefss, sigma, wave, step, curl + all base
#                    presets (incl. shaft, poly, crypten) on bert_base, 3 sessions x 5 repeats
#                    (--online-only on GPU/TPU)                                                 (~3 h)
#   glue_full        full GLUE validation sets at L=128 (RTE 277, MRPC 408, SST-2 872, MNLI-m 9815;
#                    MODEL_MAX_SAMPLES=bert_base_mnli=1000 to cap) for spline and step, length-bucketed
#                    batches, 8 shards (>=64 cores) / 4 shards, resumable, Linux only; accuracy only, so it
#                    can run on a second machine                                  (~10 h on 64 vCPUs)
#   throughput       sustained tokens/min (prefill + KVCache decode) x (B, M) in spline, step on
#                    lan, wan                                                                   (~30 min)
#   dealer           OnlineDealerServer / offline bundles vs simulated dealer (spline,sigma,wave,
#                    step,curl on bert_base, local)                                             (~10 min)
#   crypten          PriX (JAX, online) vs Curl/CrypTen (PyTorch) in curl mode (needs CRYPTEN_ROOT) (~8 min)
#   training_finetune Private Transformer fine-tuning on bert_small: LoRA vs Full x {spline,
#                    sigma, step}, 3 iters                                                      (~12 h)
#   trunc_failure    empirical truncation-failure rates on real checkpoints (probe mode:
#                    extra openings, never use its timings), 2 trials, Clopper-Pearson CIs      (~3 h)
#   real_weights     real-checkpoint layer 6 (warm-up + repeats, separate calibration data) and
#                    one-change-at-a-time attribution                                           (~2 h)
#   range            input ranges of real checkpoints (plaintext hooks) and per-preset error vs input
#                    magnitude, softmax/attention at L in {128, 512, 2048}                        (~2 h)
#   llm_fidelity     SmolLM2-135M / Qwen3-0.6B end to end on 8 WikiText-2 windows: per-layer error,
#                    next-token agreement, KL and perplexity per preset and control variant
#                    (sigma_mid, sigma_big, spline_prob)                                        (~1-2 d)
#   baselines        official SHAFT (acc mode) and PUMA (SPU sim) artifacts and PriX's shaft / puma /
#                    spline on the same GLUE subsets (head-128, seq 64)                         (~1 d)
#   fss_baselines    official SIGMA, FuseFSS, Curl & SHAFT baselines vs PriX on CPU or DEVICE=cuda
#                    GPU (implementation vs protocol decomposition; tcp loopback + float64 MAE)  (~25 min)
#   network          run_network.sh: local / lan (0.2 ms RTT, 10 Gbit/s) / wan on bert_base,
#                    --online-only pre-recorded replay                                         (~1 h)
#   multidevice      multi-TPU / multi-GPU tensor-parallel inference + data-parallel training   (~30 min)
#   tables           make_tables.py over $OUT (strict provenance guard), tables into $OUT/tables (~10 s)
#   Optional manual stages outside `all`: ext128, glue_subset1000, modern, multihost, moe,
#                    inkling, training_mnist, accuracy, ring_sweep, embedding, hardware, compile.
#
# Environment:
#   DEVICE        accelerator backend: cpu (default), cuda (or GPU=1), or tpu
#   PY            python interpreter (default: .venv/bin/python, else python3)
#   OUT           results directory (FULL default: benchmarks/results; SMOKE default: /tmp/prix_smoke_<date>)
#   PRG_FLAGS     PRG flags passed to every MPC driver (CPU default: --fss-prg auto --prng aes128;
#                 cuda/tpu default: --fss-prg auto --prng auto)
#   PRIX_PIN_CORES  core pinning in prix.runtime.launcher (FULL CPU default: 1 on
#                 Linux; unset elsewhere, since pinning needs os.sched_setaffinity)
#   PRIX_LOAD_WAIT_S  seconds a timing run waits for loadavg_1m to fall below --max-load before
#                 aborting (FULL default: 900)
#   IGNORE_LOAD=1 pass --ignore-load to drivers (SMOKE default: 1, since smoke timings are not reported)
#   INCLUDE_CHACHA20=1  also run chacha20 in stage_prg (opt-in; takes many hours)
#   FORCE_EXTERNAL=1    rerun official SHAFT/PUMA GLUE artifacts in stage_baselines even when already present
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -z "${PY:-}" ]]; then
  for c in "$ROOT/.venv/bin/python" python3; do
    if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
  done
fi
export PY
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
DEVICE="${DEVICE:-cpu}"
[[ "${GPU:-0}" == "1" ]] && DEVICE="cuda"
export DEVICE
if [[ "$DEVICE" == "cuda" ]]; then
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
elif [[ "$DEVICE" == "rocm" ]]; then
  export JAX_PLATFORMS="${JAX_PLATFORMS:-rocm,cpu}"
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  if [[ -z "${XLA_PYTHON_CLIENT_ALLOCATOR:-}" || "${XLA_PYTHON_CLIENT_ALLOCATOR}" == "cuda_async" ]]; then
    export XLA_PYTHON_CLIENT_ALLOCATOR="default"
  fi
elif [[ "$DEVICE" == "tpu" ]]; then
  unset JAX_PLATFORMS
elif [[ "$DEVICE" == "metal" || "$DEVICE" == "mps" ]]; then
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  export PRIX_DEVICE="metal"
elif [[ "$DEVICE" == "accelerate" ]]; then
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  export PRIX_MATMUL_IMPL="accelerate"
else
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}"
  export ROCR_VISIBLE_DEVICES="${ROCR_VISIBLE_DEVICES-}"
fi
SMOKE="${SMOKE:-0}"
if [[ "$SMOKE" == "1" ]]; then
  OUT="${OUT:-${TMPDIR:-/tmp}/prix_smoke_$(date +%Y%m%d_%H%M%S)}"
  IGNORE_LOAD="${IGNORE_LOAD:-1}"
else
  OUT="${OUT:-$ROOT/benchmarks/results}"
  IGNORE_LOAD="${IGNORE_LOAD:-0}"
  # Core pinning needs os.sched_setaffinity, which exists only on Linux.
  if [[ "$DEVICE" == "cpu" && "$(uname -s)" == "Linux" ]]; then
    export PRIX_PIN_CORES="${PRIX_PIN_CORES:-1}"
  fi
  # A run that directly follows another waits for the lingering load to fall.
  export PRIX_LOAD_WAIT_S="${PRIX_LOAD_WAIT_S:-900}"
fi
export OUT
mkdir -p "$OUT"
if [[ "$DEVICE" == "cpu" || "$DEVICE" == "accelerate" ]]; then
  PRG_FLAGS="${PRG_FLAGS:---fss-prg auto --prng aes128}"
else
  PRG_FLAGS="${PRG_FLAGS:---fss-prg auto --prng auto}"
fi
LOADF=""; [[ "$IGNORE_LOAD" == "1" ]] && LOADF="--ignore-load"
_loadavg() {  # 1-minute load average (Linux /proc, else sysctl / uptime)
  if [[ -r /proc/loadavg ]]; then
    cut -d' ' -f1 /proc/loadavg
  elif command -v sysctl >/dev/null 2>&1 && sysctl -n vm.loadavg >/dev/null 2>&1; then
    sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'
  else
    uptime | sed -E 's/.*load averages?: *//' | tr -d ',' | awk '{print $1}'
  fi
}
_wait_load() {
  local maxl="${1:-0}" waited=0 limit="${PRIX_LOAD_WAIT_S:-900}"
  [[ "$IGNORE_LOAD" == "1" ]] && return 0
  awk -v m="$maxl" 'BEGIN { exit !(m + 0 > 0) }' || return 0
  while awk -v m="$maxl" -v l="$(_loadavg)" 'BEGIN { exit !(l + 0 > m + 0) }'; do
    (( waited >= limit )) && break
    sleep 5
    (( waited += 5 ))
  done
}
CPU="$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.cpu_slug())")"
GPU_SLUG="cuda"
if [[ "$DEVICE" == "cuda" || "$DEVICE" == "rocm" ]]; then
  GPU_SLUG="$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.gpu_slug('$DEVICE'))")"
fi
if [[ "$DEVICE" == "cuda" || "$DEVICE" == "rocm" ]]; then
  DEV_TAG="gpu"
  HW_SLUG="$GPU_SLUG"
elif [[ "$DEVICE" == "tpu" ]]; then
  DEV_TAG="tpu"
  HW_SLUG="${TPU_SLUG:-tpu}"
elif [[ "$DEVICE" == "metal" || "$DEVICE" == "mps" ]]; then
  DEV_TAG="metal"
  HW_SLUG="${METAL_SLUG:-$CPU}"
elif [[ "$DEVICE" == "accelerate" ]]; then
  DEV_TAG="accelerate"
  HW_SLUG="${ACCELERATE_SLUG:-$CPU}"
else
  DEV_TAG="cpu"
  HW_SLUG="$CPU"
fi
FSS="$PY benchmarks/benchmark_fss_modes.py"
LOG="$OUT/run_studies.log"

ablation_variants() {  # every preset the ablation table compares against + benchmarks/variants_ablation.py
  "$PY" - <<'EOF'
import sys
sys.path.insert(0, "benchmarks")
import benchmark_fss_modes as b
print(",".join(dict.fromkeys(["spline", "sigma", "fusefss", "wave", "grotto", "step", "curl", "poly", "shaft", "crypten", *b.NUMERICS_ABLATION])))
EOF
}

# ------------------------------------------------------------------------------------- stages
stage_smoke() {  # tiny inputs in $OUT/smoke (its own directory, so it never replaces FULL results)
  local d="$OUT/smoke"
  mkdir -p "$d/tables"
  $FSS --modes spline,sigma --models bert_base_16 --n-prim 64 --repeats 3 --skip-sublayers $PRG_FLAGS $LOADF \
    --out "$d/fss_modes_cpu_${CPU}.json" || return 1
  "$PY" benchmarks/real_weights.py --models smollm2_135m --layers 2 --seq 16 --variants spline --repeats 2 $PRG_FLAGS $LOADF \
    --out "$d/real_weights_cpu_${CPU}.json" || return 1
  "$PY" benchmarks/make_tables.py --results-dir "$d" --tables-dir "$d/tables" --no-docs || return 1
  test -s "$d/tables/fss_keysize.tex" && test -s "$d/tables/real_weights.tex"
}

stage_fss_main() {
  local fss_stem="fss_modes_cpu"
  if [[ "$DEVICE" == "cuda" || "$DEVICE" == "rocm" ]]; then
    fss_stem="fss_modes_gpu"
  elif [[ "$DEVICE" == "tpu" ]]; then
    fss_stem="fss_modes_tpu"
  elif [[ "$DEVICE" == "metal" || "$DEVICE" == "mps" ]]; then
    fss_stem="fss_modes_metal"
  fi
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --device "$DEVICE" --modes spline,sigma,fusefss --models bert_base_16 --n-prim 64 --repeats 2 --skip-sublayers $PRG_FLAGS $LOADF \
      --out "$OUT/${fss_stem}_${HW_SLUG}.json" || return 1
    $FSS --device "$DEVICE" --modes spline --models bert_base_16 --skip-primitives --skip-sublayers --repeats 2 --online-only $PRG_FLAGS $LOADF \
      --out "$OUT/${fss_stem}_online_${HW_SLUG}.json"
    return
  fi
  $FSS --device "$DEVICE" --models bert_base,bert_large,gpt2_64,gpt2_128 --n-prim 4096 --repeats 10 $PRG_FLAGS $LOADF \
    --out "$OUT/${fss_stem}_${HW_SLUG}.json" || return 1
  if [[ "$DEVICE" != "cpu" ]]; then
    $FSS --device "$DEVICE" --models bert_base,bert_large,gpt2_64,gpt2_128 --skip-primitives --skip-sublayers --repeats 10 --online-only \
      $PRG_FLAGS $LOADF --out "$OUT/${fss_stem}_online_${HW_SLUG}.json"
  fi
}

pareto_variants() {  # every resolution-sweep point + all ten base presets
  "$PY" - <<'EOF'
import sys
sys.path.insert(0, "benchmarks")
import variants_sweep as s
print(",".join(dict.fromkeys([*s.SWEEP_LEVELS, "shaft", "poly", "crypten", *s.SWEEP_VARIANTS])))
EOF
}

stage_pareto() {
  local V; V="$(pareto_variants)"
  local stem="fss_pareto_${DEV_TAG}"
  local mode_flags=""
  if [[ "$DEVICE" != "cpu" ]]; then
    stem="${stem}_online"
    mode_flags="--online-only"
  fi
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --device "$DEVICE" --modes spline,spline@+1,step,step@+1,shaft --models bert_base --skip-primitives --skip-sublayers --repeats 1 --sessions 1 \
      $mode_flags $PRG_FLAGS $LOADF --out "$OUT/${stem}_${HW_SLUG}.json" || return 1
    if [[ "$DEVICE" == "cpu" ]]; then
      "$PY" benchmarks/real_weights.py --models qwen3_06b --layers 6 --seq 16 --repeats 1 --sessions 1 \
        --variants step,step@+1,curl,curl@+1 $PRG_FLAGS $LOADF \
        --out "$OUT/real_weights_pareto_cpu_${HW_SLUG}.json"
    fi
    return
  fi
  $FSS --device "$DEVICE" --modes "$V" --models bert_base --skip-primitives --skip-sublayers --repeats 5 --sessions 3 \
    $mode_flags $PRG_FLAGS $LOADF --out "$OUT/${stem}_${HW_SLUG}.json" || return 1
  if [[ "$DEVICE" == "cpu" ]]; then
    "$PY" benchmarks/real_weights.py --models qwen3_06b --layers 6 --seq 128 --repeats 5 --sessions 3 \
      --variants grotto@-1,grotto@-0.5,grotto,grotto@+0.5,grotto@+1,grotto@+1.5,wave@-2,wave@-1,wave,wave@+1,wave@+2,sigma@-2,sigma@-1,sigma,sigma@+1,sigma@+2,sigma@+3,fusefss@-1,fusefss@-0.5,fusefss,fusefss@+0.5,fusefss@+1,step@-2,step@-1,step,step@+1,step@+2,curl@-1,curl,curl@+1,curl@+2,curl@+3,shaft,poly,crypten \
      $PRG_FLAGS $LOADF --out "$OUT/real_weights_pareto_cpu_${HW_SLUG}.json"
  fi
}

stage_ablation() {
  local V; V="$(ablation_variants)"
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --modes spline,sigma,sigma_big,spline_prob,table,table_lutonly,fusefss,fusefss_matched --models bert_base --skip-primitives --skip-sublayers --repeats 1 --sessions 1 \
      $PRG_FLAGS $LOADF --out "$OUT/fss_ablation_cpu_${CPU}.json"
    return
  fi
  $FSS --modes "$V" --models bert_base,bert_base_full --skip-primitives --skip-sublayers --repeats 5 --sessions 3 $PRG_FLAGS $LOADF \
    --out "$OUT/fss_ablation_cpu_${CPU}.json"
}

glue_driver() {  # $1 = FULL | SUBSET1000
  local fp pr lc
  lc="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
  fp="$(echo "$PRG_FLAGS" | sed -n 's/.*--fss-prg \([^ ]*\).*/\1/p')"; pr="$(echo "$PRG_FLAGS" | sed -n 's/.*--prng \([^ ]*\).*/\1/p')"
  if [[ "$SMOKE" == "1" ]]; then
    SMOKE=1 PY="$PY" FSS_PRG="$fp" PRNG="$pr" OUT_DIR="$OUT/glue_$1_smoke" MERGED="$OUT/glue_${lc}_${CPU}.json" \
      bash benchmarks/run_glue_full.sh
  else
    MODE="$1" PY="$PY" FSS_PRG="$fp" PRNG="$pr" OUT_DIR="$OUT/glue_${lc}" MERGED="$OUT/glue_${lc}_${CPU}.json" \
      bash benchmarks/run_glue_full.sh
  fi
}
stage_glue_full() { glue_driver FULL; }
stage_glue_subset1000() { glue_driver SUBSET1000; }

stage_training_mnist() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_training.py --dataset mnist --models logreg,mlp --train-n 512 --test-n 512 --epochs 1 \
      --eval-every 4 --iters 3 $PRG_FLAGS $LOADF --out "$OUT/training_mnist_cpu.json"
    return
  fi
  "$PY" benchmarks/benchmark_training.py --dataset mnist --models logreg,mlp,lenet --epochs 3 --eval-every 313 --iters 10 \
    $PRG_FLAGS $LOADF --out "$OUT/training_mnist_cpu.json"
}

stage_training_finetune() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_finetuning.py --models tiny_bert --modes spline,sigma,step --regimes lora,full \
      --net lan --train-n 16 --test-n 16 --batch-size 4 --microbatches 1,2 --epochs 1 --iters 2 \
      $PRG_FLAGS $LOADF --out "$OUT/training_finetune_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/benchmark_finetuning.py --models bert_small --modes spline,sigma,step \
    --regimes lora,full --net wan --batch-size 16 --microbatches 1,2,4 --epochs 2 --iters 3 \
    $PRG_FLAGS $LOADF --out "$OUT/training_finetune_cpu_${CPU}.json"
}

stage_throughput() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_throughput.py --device "$DEVICE" --modes spline,step --nets lan,wan \
      --prefill-models bert_base --seq-len 16 --decode-models smollm2_block \
      --batch-sizes 1,4 --microbatches 1,2 --prompt-len 8 --new-tokens 3 \
      --warmup 1 --repeats 2 $PRG_FLAGS $LOADF --out "$OUT/throughput_${DEV_TAG}_${HW_SLUG}.json"
    return
  fi
  "$PY" benchmarks/benchmark_throughput.py --device "$DEVICE" --modes spline,step --nets lan,wan \
    --prefill-models bert_base,smollm2_135m --decode-models smollm2_block,gpt2_block \
    --batch-sizes 1,4,8,16 --microbatches 1,2,4 --prompt-len 64 --new-tokens 16 \
    --warmup 1 --repeats 5 $PRG_FLAGS $LOADF --out "$OUT/throughput_${DEV_TAG}_${HW_SLUG}.json"
}

stage_modern() {
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --modes spline,sigma --models smollm2_135m --skip-primitives --skip-sublayers --repeats 1 \
      $PRG_FLAGS $LOADF --out "$OUT/fss_modern_cpu_${CPU}.json"
    return
  fi
  $FSS --modes spline,wave,grotto,sigma,fusefss,step,curl,shaft,poly \
    --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full \
    --skip-primitives --skip-sublayers --repeats 3 $PRG_FLAGS $LOADF \
    --out "$OUT/fss_modern_cpu_${CPU}.json"
}

stage_moe() {
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --modes spline --models moonlight_moe --skip-primitives --skip-sublayers --repeats 1 --online-only \
      --moe-routing oblivious --topk-method argmax $PRG_FLAGS $LOADF \
      --out "$OUT/moe_oblivious_argmax_cpu_${CPU}.json"
    return
  fi
  for r in oblivious revealed; do
    for t in pairwise argmax; do
      $FSS --modes spline --models moonlight_moe --skip-primitives --skip-sublayers --repeats 3 --online-only \
        --moe-routing "$r" --topk-method "$t" $PRG_FLAGS $LOADF \
        --out "$OUT/moe_${r}_${t}_cpu_${CPU}.json" || return 1
    done
  done
}

stage_inkling() {
  if [[ "$SMOKE" == "1" ]]; then
    $FSS --modes spline --models inkling2_tiny_loop --skip-primitives --skip-sublayers --repeats 1 --online-only \
      --moe-routing oblivious --topk-method pairwise $PRG_FLAGS $LOADF \
      --out "$OUT/inkling_smoke_cpu_${CPU}.json"
    return
  fi
  for r in oblivious revealed; do
    $FSS --modes spline --models inkling2_mini,inkling2_mini_full_attn --skip-primitives --skip-sublayers --repeats 3 --online-only \
      --moe-routing "$r" --topk-method pairwise $PRG_FLAGS $LOADF \
      --out "$OUT/inkling_${r}_pairwise_cpu_${CPU}.json" || return 1
  done
}

stage_dealer() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_dealer.py --modes spline,sigma --models tiny --n 1 --net local $PRG_FLAGS $LOADF \
      --out "$OUT/dealer_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/benchmark_dealer.py --modes spline,sigma,wave,step,curl --models bert_base --n 3 --net local $PRG_FLAGS $LOADF \
    --out "$OUT/dealer_cpu_${CPU}.json"
}

_apple_chip() {
  if command -v sysctl >/dev/null 2>&1; then
    sysctl -n machdep.cpu.brand_string 2>/dev/null | sed -E 's/^Apple //'
  fi
}

_hw_label() {
  if [[ "$DEVICE" == "cuda" ]]; then
    local g=""
    if command -v nvidia-smi >/dev/null 2>&1; then
      g="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n1 | sed -E 's/^NVIDIA //; s/^Tesla //')"
    fi
    echo "${g:-CUDA GPU}"
  elif [[ "$DEVICE" == "tpu" ]]; then
    echo "${TPU_LABEL:-TPU}"
  elif [[ "$DEVICE" == "metal" || "$DEVICE" == "mps" ]]; then
    local chip def="Metal"
    chip="$(_apple_chip)"
    [[ -n "$chip" ]] && def="${chip} Metal"
    echo "${METAL_LABEL:-$def}"
  elif [[ "$DEVICE" == "accelerate" ]]; then
    local chip def="Accelerate"
    chip="$(_apple_chip)"
    [[ -n "$chip" ]] && def="${chip} Accelerate"
    echo "${ACCELERATE_LABEL:-$def}"
  elif [[ "$DEVICE" == "rocm" ]]; then
    local g=""
    g="$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.gpu_model('rocm') or '')" 2>/dev/null || true)"
    echo "${ROCM_LABEL:-${g:-ROCm GPU}}"
  else
    echo "CPU"
  fi
}

stage_hardware() {
  local lbl; lbl="$(_hw_label)"
  local run_dev="$DEVICE"
  [[ "$DEVICE" == "accelerate" ]] && run_dev="cpu"
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_hardware.py --bench hardware --device "$run_dev" --label "$lbl" --mode "${HARDWARE_MODE:-step}" --smoke \
      --repeats 2 --matmul-repeats 3 --online-only ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} $PRG_FLAGS $LOADF \
      --out "$OUT/hardware_${DEV_TAG}_${HW_SLUG}.json"
    return
  fi
  "$PY" benchmarks/benchmark_hardware.py --bench hardware --device "$run_dev" --label "$lbl" --mode "${HARDWARE_MODE:-step}" \
    --repeats 5 --matmul-repeats 10 --online-only ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} $PRG_FLAGS $LOADF \
    --out "$OUT/hardware_${DEV_TAG}_${HW_SLUG}.json"
}

stage_compile() {
  local lbl; lbl="$(_hw_label)"
  local run_dev="$DEVICE"
  [[ "$DEVICE" == "accelerate" ]] && run_dev="cpu"
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_hardware.py --bench compile --device "$run_dev" --label "$lbl" --smoke \
      ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} $PRG_FLAGS $LOADF --out "$OUT/compile_${DEV_TAG}_${HW_SLUG}.json"
    return
  fi
  "$PY" benchmarks/benchmark_hardware.py --bench compile --device "$run_dev" --label "$lbl" \
    ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} $PRG_FLAGS $LOADF --out "$OUT/compile_${DEV_TAG}_${HW_SLUG}.json"
}

stage_embedding() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_embedding.py --models tiny --seq-lens 1,8 --repeats 1 $PRG_FLAGS $LOADF \
      --out "$OUT/embedding_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/benchmark_embedding.py $PRG_FLAGS $LOADF --out "$OUT/embedding_cpu_${CPU}.json"
}

stage_crypten() {
  local croot="${CRYPTEN_ROOT:-}"
  if [[ -z "$croot" && -d "$ROOT/../curl" ]]; then
    croot="$ROOT/../curl"
  elif [[ -z "$croot" && -d "$ROOT/baselines/third_party/curl" ]]; then
    croot="$ROOT/baselines/third_party/curl"
  fi
  if [[ -z "$croot" || ! -d "$croot" ]]; then
    if [[ "$SMOKE" == "1" ]]; then
      echo "stage_crypten: skipping SMOKE (set CRYPTEN_ROOT to a jimouris/curl checkout)"
      return 0
    fi
    echo "stage_crypten FULL requires CRYPTEN_ROOT=/path/to/jimouris/curl" >&2
    return 1
  fi
  local sroot="${SHAFT_ROOT:-}"
  if [[ -z "$sroot" && -d "$ROOT/baselines/third_party/shaft" ]]; then
    sroot="$ROOT/baselines/third_party/shaft"
  fi
  local -a extra=()
  local cmodes="curl,shaft,poly,crypten"
  if [[ -n "$sroot" && -d "$sroot" ]]; then
    extra+=(--shaft-root "$sroot")
  elif [[ "$SMOKE" == "1" ]]; then
    echo "stage_crypten: SHAFT_ROOT not found; running SMOKE on curl,poly,crypten"
    cmodes="curl,poly,crypten"
  else
    echo "stage_crypten FULL requires SHAFT_ROOT=/path/to/andeskyl/SHAFT (or baselines/third_party/shaft)" >&2
    return 1
  fi
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/benchmark_prix_vs_crypten.py --framework rotate --device "$DEVICE" \
      --modes "$cmodes" --warmup 0 --repeats 1 --llm-warmup 0 --llm-repeats 1 \
      $PRG_FLAGS $LOADF --crypten-root "$croot" ${extra[@]+"${extra[@]}"} --out "$OUT/${DEV_TAG}_${HW_SLUG}.json" --overwrite
    return
  fi
  "$PY" benchmarks/benchmark_prix_vs_crypten.py --framework rotate --device "$DEVICE" \
    --modes "$cmodes" --comm-stats --repeats 5 --llm-repeats 5 \
    $PRG_FLAGS $LOADF --crypten-root "$croot" ${extra[@]+"${extra[@]}"} --out "$OUT/${DEV_TAG}_${HW_SLUG}.json" --overwrite
}

stage_trunc_failure() {
  local T="$PY benchmarks/trunc_failure_study.py"
  if [[ "$SMOKE" == "1" ]]; then
    $T --models smollm2_135m --layers 6 --presets crypten_prob,spline --trials 2 --seq 16 --stress --stress-n 5000 \
      --stress-presets spline,sigma $PRG_FLAGS --out "$OUT/trunc_failure_${CPU}.json"
    return
  fi
  # SIGMA-ARS / Step-ARS presets and the non-FSS TruncPr variants: rare events, 2 trials still yields >1e8 calls
  $T --layers 2,6,12 --trials 2 --seq 64 --stress --stress-n 2000 $PRG_FLAGS \
    --out "$OUT/trunc_failure_${CPU}.json"
}

stage_prg() {
  local models="bert_base" reps=10 variants="spline,fusefss,sigma,wave,grotto" extra="--skip-primitives --skip-sublayers"
  local prgs="aes128 chacha12"
  [[ "${INCLUDE_CHACHA20:-0}" == "1" ]] && prgs="$prgs chacha20"
  # SMOKE: one primitive per PRG code path (AES-NI, ChaCha); the block dominates the run time
  if [[ "$SMOKE" == "1" ]]; then models=""; reps=2; variants="spline"; extra="--skip-sublayers --n-prim 64 --primitives gelu"; prgs="aes128 chacha12"; fi
  local ok=0
  for k in $prgs; do
    case "$k" in
      aes128) f="--fss-prg aes128";;
      chacha*) f="--fss-prg chacha --fss-prg-rounds ${k#chacha}";;
    esac
    # Beaver/mask PRNG fixed to AES for every column: only the FSS tree PRG varies
    $FSS --modes "$variants" --models "$models" --repeats "$reps" $extra $f --prng aes128 $LOADF \
      --out "$OUT/fss_prg_${k}_cpu_${CPU}.json" || ok=1
  done
  return $ok
}

stage_real_weights() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/real_weights.py --models smollm2_135m --layers 2 --seq 16 --variants spline,crypten --repeats 2 \
      $PRG_FLAGS $LOADF --out "$OUT/real_weights_cpu_${CPU}.json" || return 1
    "$PY" benchmarks/real_weights_attribution.py --models smollm2_135m --seq 16 --layer 2 $PRG_FLAGS \
      --out "$OUT/real_weights_attribution_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/real_weights.py --layers 6 --repeats 3 $PRG_FLAGS $LOADF --out "$OUT/real_weights_cpu_${CPU}.json" || return 1
  "$PY" benchmarks/real_weights_attribution.py $PRG_FLAGS --out "$OUT/real_weights_attribution_cpu_${CPU}.json" || return 1
  "$PY" benchmarks/real_weights_attribution.py --gemma $PRG_FLAGS --out "$OUT/real_weights_attribution_gemma_cpu_${CPU}.json"
}

stage_network() {
  DEVICE="$DEVICE" SMOKE="$SMOKE" OUT="$OUT" PRG="$PRG_FLAGS" EXTRA="$LOADF" bash benchmarks/run_network.sh
}

stage_multihost() {
  local certs="$OUT/certs"
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" examples/multi_party_tcp.py --generate-certs "$certs" >/dev/null || return 1
    local base=$((29700 + RANDOM % 200))
    local peers="127.0.0.1:${base},127.0.0.1:$((base + 1))"
    local args="--modes spline --models bert_base_16 --skip-primitives --skip-sublayers --repeats 2 $PRG_FLAGS --ignore-load --peers $peers --tls-dir $certs --out $OUT/fss_multihost_loopback_${CPU}.json"
    $FSS --rank 1 $args > "$OUT/multihost_rank1.log" 2>&1 &
    local pid=$!
    $FSS --rank 0 $args || { kill $pid 2>/dev/null; return 1; }
    wait $pid
    return
  fi
  if [[ -z "${RANK:-}" || -z "${PEERS:-}" ]]; then
    echo "multihost FULL: set RANK=0|1 and PEERS=hostA:port,hostB:port (and TLS_DIR=dir with ca.pem, party<r>.pem/.key;"
    echo "generate once with: $PY examples/multi_party_tcp.py --generate-certs DIR, then copy to both hosts)."
    echo "NO_TLS=1 instead runs plaintext TCP on a trusted isolated network (recorded in the results)."
    return 1
  fi
  local peer_host; peer_host="$(echo "$PEERS" | cut -d, -f$((1 - RANK + 1)) | cut -d: -f1)"
  { echo "# ping"; ping -c 100 -i 0.2 "$peer_host" 2>&1 | tail -3; echo "# iperf3"; (command -v iperf3 >/dev/null && iperf3 -c "$peer_host" -t 10 2>&1 | tail -4) || echo "iperf3 not installed"; } \
    > "$OUT/multihost_link_rank${RANK}.txt"
  $FSS --rank "$RANK" --peers "$PEERS" ${TLS_DIR:+--tls-dir "$TLS_DIR"} ${NO_TLS:+--no-tls} --modes spline,sigma,wave \
    --models bert_base,bert_base_full --skip-primitives --skip-sublayers --repeats 5 $PRG_FLAGS $LOADF \
    --out "$OUT/fss_multihost_cpu_${CPU}.json" || return 1
  $FSS --rank "$RANK" --peers "$PEERS" ${TLS_DIR:+--tls-dir "$TLS_DIR"} ${NO_TLS:+--no-tls} --modes spline,sigma,wave \
    --models bert_base,bert_base_full --skip-primitives --skip-sublayers --repeats 5 --online-only $PRG_FLAGS $LOADF \
    --out "$OUT/fss_multihost_online_cpu_${CPU}.json"
}

stage_multidevice() {
  if [[ "$SMOKE" == "1" ]]; then
    XLA_FLAGS="${XLA_FLAGS:---xla_force_host_platform_device_count=4}" \
      "$PY" benchmarks/benchmark_multidevice.py --device cpu \
      --modes "${MULTIDEV_MODES:-sigma,spline}" \
      --infer-model tiny_tp --tp-degrees 1,2 \
      --train-model tiny_bert --dp-degrees 1,2 --dp-per-device-batch 2 \
      --regime lora,full --warmup 1 --iters 2 $PRG_FLAGS --ignore-load \
      --output "$OUT/multidevice_${DEV_TAG}_${HW_SLUG}.json"
    return
  fi
  if [[ "$DEVICE" == "cpu" && -z "${RANK:-}" && -z "${PEERS:-}" ]]; then
    echo "multidevice FULL: set DEVICE=tpu (or DEVICE=cuda|rocm), and RANK=0|1 PEERS=hostA:port,hostB:port for two-slice runs." >&2
    return 1
  fi
  "$PY" benchmarks/benchmark_multidevice.py --device "$DEVICE" \
    --modes "${MULTIDEV_MODES:-sigma,spline}" \
    ${RANK:+--rank "$RANK"} ${PEERS:+--peers "$PEERS"} \
    ${TLS_DIR:+--tls-dir "$TLS_DIR"} ${NO_TLS:+--no-tls} \
    --infer-model "${MULTIDEV_INFER_MODEL:-qwen3_8b}" \
    --tp-degrees "${TP_DEGREES:-1,2,4,8}" \
    ${MAX_CHIP_GB:+--max-chip-gb "$MAX_CHIP_GB"} \
    --train-model "${MULTIDEV_TRAIN_MODEL:-bert_small}" \
    --dp-degrees "${DP_DEGREES:-1,2,4,8}" \
    --regime "${MULTIDEV_REGIMES:-lora,full}" \
    --warmup 1 --iters 5 $PRG_FLAGS $LOADF \
    --output "$OUT/multidevice_${DEV_TAG}_${HW_SLUG}.json"
}

stage_accuracy() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/accuracy_sweep.py --modes spline,sigma,shaft --reps 2 $PRG_FLAGS $LOADF \
      --out "$OUT/accuracy_sweep_${CPU}.json"
    return
  fi
  "$PY" benchmarks/accuracy_sweep.py --reps 10 $PRG_FLAGS $LOADF --out "$OUT/accuracy_sweep_${CPU}.json"
}

stage_ring_sweep() {
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/ring_sweep.py --modes spline,shaft --precisions 16 --seq 16 $PRG_FLAGS $LOADF \
      --out "$OUT/ring_sweep_${CPU}.json"
    return
  fi
  "$PY" benchmarks/ring_sweep.py $PRG_FLAGS $LOADF --out "$OUT/ring_sweep_${CPU}.json"
}

stage_range() {  # real-checkpoint input ranges (plaintext) + per-preset error vs input magnitude (MPC)
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/range_study.py --models smollm2_135m --n-glue 4 --n-windows 2 --source builtin --variants spline,shaft --lengths 128 \
      $PRG_FLAGS --out "$OUT/range_study_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/range_study.py $PRG_FLAGS --out "$OUT/range_study_cpu_${CPU}.json"
}

stage_llm_fidelity() {  # whole decoder LMs: per-layer error, next-token agreement, KL, perplexity
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" benchmarks/llm_fidelity.py --models smollm2_135m --variants spline --n-seq 1 --seq 16 --source builtin \
      --layers 2 $PRG_FLAGS --out "$OUT/llm_fidelity_cpu_${CPU}.json"
    return
  fi
  "$PY" benchmarks/llm_fidelity.py --models smollm2_135m,qwen3_06b --n-seq 8 --seq 128 $PRG_FLAGS \
    --out "$OUT/llm_fidelity_cpu_${CPU}.json"
}

_has_baseline_run() {  # $1 = json path, $2 = run key in "runs"
  [[ -s "$1" ]] && "$PY" - "$1" "$2" <<'EOF'
import json, sys
try:
    with open(sys.argv[1]) as f:
        d = json.load(f)
except Exception:
    sys.exit(1)
runs = d.get("runs") or {}
sys.exit(0 if isinstance(runs, dict) and sys.argv[2] in runs else 1)
EOF
}

stage_baselines() {  # official SHAFT / PUMA artifacts and PriX's presets on the same GLUE subsets
  local SV="$ROOT/baselines/third_party/venvs/shaft/bin/python" PV="$ROOT/baselines/third_party/venvs/spu/bin/python"
  local subsets="sst2_head_n128 mrpc_head_n128 mnli_head_n128"
  [[ "$SMOKE" == "1" ]] && subsets="sst2_head_n4"
  for sub in $subsets; do
    local task="${sub%%_*}"
    local n="${sub##*_n}"
    local rkey="bert_base_${task}_n${n}_s64"
    if [[ "$SMOKE" == "1" || "${FORCE_EXTERNAL:-0}" == "1" ]] || ! _has_baseline_run "$OUT/shaft_glue_cpu.json" "$rkey"; then
      [[ -x "$SV" ]] || bash baselines/shaft/setup.sh || return 1
      "$SV" baselines/shaft/run_shaft_glue.py --subset "$sub" --seq-len 64 --mode acc \
        --out "$OUT/shaft_glue_cpu.json" || return 1
    else
      echo "stage_baselines: reusing existing SHAFT $rkey in $OUT/shaft_glue_cpu.json (set FORCE_EXTERNAL=1 to rerun)"
    fi
    if [[ "$SMOKE" == "1" || "${FORCE_EXTERNAL:-0}" == "1" ]] || ! _has_baseline_run "$OUT/puma_glue_cpu.json" "$rkey"; then
      [[ -x "$PV" ]] || bash baselines/spu/setup.sh || return 1
      "$PV" baselines/spu/run_puma_glue.py --subset "$sub" --seq-len 64 --mode sim --approx puma \
        --out "$OUT/puma_glue_cpu.json" || return 1
    else
      echo "stage_baselines: reusing existing PUMA $rkey in $OUT/puma_glue_cpu.json (set FORCE_EXTERNAL=1 to rerun)"
    fi
    "$PY" benchmarks/benchmark_glue.py --models "bert_base_${task}" --variants shaft,puma,spline \
      --subset-file "baselines/subsets/${sub}.json" --seq-len 64 $PRG_FLAGS --out-dir "$OUT/glue_baselines" || return 1
  done
  "$PY" benchmarks/merge_glue_shards.py --in-dir "$OUT/glue_baselines" --out "$OUT/glue_baselines_${CPU}.json"
}

stage_fss_baselines() {  # official SIGMA, FuseFSS, Curl & SHAFT baselines vs PriX (CPU or DEVICE=cuda GPU)
  if [[ "$DEVICE" == "cuda" ]]; then
    local -a gpu_flags=(--device cuda --auto-setup --include-pytorch --out-dir "$OUT" --out "$OUT/compare_fss_gpu.json")
    local ngpu=0
    if command -v nvidia-smi >/dev/null 2>&1; then
      ngpu="$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')"
    fi
    if [[ "${SINGLE_GPU:-0}" == "1" || "$ngpu" -lt 2 ]]; then
      gpu_flags+=(--single-gpu)
    fi
    if [[ "$SMOKE" == "1" ]]; then
      gpu_flags+=(--smoke)
    elif [[ "$IGNORE_LOAD" == "1" ]]; then
      gpu_flags+=(--ignore-load)
    fi
    "$PY" benchmarks/compare_fss_baselines.py "${gpu_flags[@]}"
    return
  fi
  if [[ "$DEVICE" != "cpu" ]]; then
    echo "stage_fss_baselines: official SIGMA/FuseFSS baselines support DEVICE=cpu or DEVICE=cuda only (got DEVICE=$DEVICE)" >&2
    return 1
  fi
  local SB="$ROOT/baselines/third_party/sigma-cpu-build/bench_sigma_cpu"
  local FB="$ROOT/baselines/third_party/fusefss-cpu-build/bench_fusefss_cpu"
  [[ -x "$SB" ]] || bash baselines/sigma/setup_cpu.sh || return 1
  [[ -x "$FB" ]] || bash baselines/fusefss/setup_cpu.sh || return 1
  ( source "$ROOT/baselines/common/env.sh" && clone_pytorch_baselines ) || return 1
  if [[ "$SMOKE" == "1" ]]; then
    "$PY" baselines/sigma/run_sigma_cpu.py --primitives gelu,silu --n-prim 64 \
      --skip-sublayers --models bert_base_16 --warmup 0 --repeats 2 --threads 2 \
      --out "$OUT/sigma_official_cpu_${CPU}.json" || return 1
    "$PY" baselines/fusefss/run_fusefss_cpu.py \
      --primitives gelu,silu,exp,reciprocal,inv_sqrt --n-prim 256 \
      --skip-sublayers --warmup 0 --repeats 2 --threads 2 \
      --out "$OUT/fusefss_official_cpu_${CPU}.json" || return 1
    $FSS --modes spline,fusefss,sigma,sigma_paper --models bert_base_16 \
      --primitives gelu,silu,exp,reciprocal,inv_sqrt --n-prim 256 --repeats 2 \
      --skip-sublayers --online-only $PRG_FLAGS $LOADF \
      --out "$OUT/fss_baselines_prix_cpu_${CPU}.json" || return 1
    "$PY" benchmarks/benchmark_prix_vs_crypten.py --framework rotate --device cpu \
      --modes curl_gmw,curl,shaft,spline --prix-inline --prix-online-only --comm-stats \
      --skip-micro \
      --llm-models BertBase $PRG_FLAGS $LOADF \
      --warmup 0 --repeats 1 --llm-warmup 0 --llm-repeats 1 \
      --crypten-root "$ROOT/baselines/third_party/curl" \
      --shaft-root "$ROOT/baselines/third_party/shaft" \
      --out "$OUT/pytorch_baselines_cpu_${CPU}.json" --overwrite
    return
  fi
  local maxl="${PRIX_MAX_LOAD:-2.0}"
  [[ "$IGNORE_LOAD" == "1" ]] && maxl="0"
  _wait_load "$maxl"
  "$PY" baselines/sigma/run_sigma_cpu.py --primitives gelu,silu --n-prim 4096 \
    --models bert_base,bert_base_16 --warmup 1 --repeats 5 \
    --threads "${SIGMA_THREADS:-4}" --max-load "$maxl" \
    --out "$OUT/sigma_official_cpu_${CPU}.json" || return 1
  _wait_load "$maxl"
  "$PY" baselines/fusefss/run_fusefss_cpu.py \
    --primitives gelu,silu,exp,reciprocal,inv_sqrt --n-prim 4096 \
    --warmup 1 --repeats 5 --threads "${FUSEFSS_THREADS:-4}" \
    --max-load "$maxl" --out "$OUT/fusefss_official_cpu_${CPU}.json" || return 1
  $FSS --modes spline,fusefss,sigma,sigma_paper --models bert_base,bert_base_16 \
    --primitives gelu,silu,exp,reciprocal,inv_sqrt --n-prim 4096 --repeats 10 \
    --online-only $PRG_FLAGS $LOADF \
    --out "$OUT/fss_baselines_prix_cpu_${CPU}.json" || return 1
  "$PY" benchmarks/benchmark_prix_vs_crypten.py --framework rotate --device cpu \
    --modes curl_gmw,curl,shaft,spline --prix-inline --prix-online-only --comm-stats \
    --skip-micro --llm-models BertBase \
    --max-load "${PRIX_MAX_LOAD:-2.0}" $PRG_FLAGS $LOADF \
    --warmup 2 --repeats 5 --llm-warmup 1 --llm-repeats 5 \
    --crypten-root "$ROOT/baselines/third_party/curl" \
    --shaft-root "$ROOT/baselines/third_party/shaft" \
    --out "$OUT/pytorch_baselines_cpu_${CPU}.json" --overwrite
}

stage_ext128() {  # 12L BERT-base (L=128) PriX vs official external artifacts under tc netem
  SMOKE="$SMOKE" OUT="$OUT" DEVICE="$DEVICE" PY="$PY" \
    IGNORE_LOAD="$IGNORE_LOAD" \
    bash "$ROOT/benchmarks/run_external_bert128.sh"
}

stage_tables() {  # every table from the stage outputs in $OUT, with the provenance guard (strict)
  mkdir -p "$OUT/tables"
  "$PY" benchmarks/make_tables.py --results-dir "$OUT" --tables-dir "$OUT/tables" --no-docs
}

STAGES_ALL="smoke fss_main throughput dealer ablation pareto glue_full training_finetune real_weights range llm_fidelity trunc_failure baselines fss_baselines network crypten multidevice tables"

run_stage() {
  local s="$1" t0 t1 rc
  if ! declare -F "stage_$s" >/dev/null; then echo "unknown stage: $s (known: $STAGES_ALL)"; return 2; fi
  echo "=== [$(date -u +%FT%TZ)] stage $s (SMOKE=$SMOKE, OUT=$OUT, load $(_loadavg))" | tee -a "$LOG"
  t0=$(date +%s)
  "stage_$s" 2>&1 | tee -a "$OUT/stage_$s.log"
  rc=${PIPESTATUS[0]}
  t1=$(date +%s)
  local res="PASS"; [[ $rc -ne 0 ]] && res="FAIL(rc=$rc)"
  echo "=== stage $s: $res in $((t1 - t0)) s" | tee -a "$LOG"
  SUMMARY+=("$s	$res	$((t1 - t0)) s")
  return $rc
}

if [[ $# -eq 0 ]]; then
  sed -n '2,/^set -uo pipefail$/p' "$0" | sed '$d'
  exit 2
fi
STAGES="$*"
[[ "$STAGES" == "all" ]] && STAGES="$STAGES_ALL"
if [[ "$*" == "all" && "$SMOKE" != "1" ]]; then
  local_stages=()
  for _s in $STAGES; do
    [[ "$_s" == "smoke" ]] && continue
    if [[ "$_s" == "multidevice" && "$DEVICE" == "cpu" && -z "${RANK:-}" && -z "${PEERS:-}" ]]; then
      echo "=== skipping stage multidevice in 'all' on single-host CPU (run with DEVICE=cuda|rocm|tpu) ===" | tee -a "$LOG"
      continue
    fi
    local_stages+=("$_s")
  done
  STAGES="${local_stages[*]}"
fi
SUMMARY=()
FAILED=0
for s in $STAGES; do
  run_stage "$s" || FAILED=1
done
echo
echo "stage	result	wall time   (SMOKE=$SMOKE, results in $OUT)" | tee -a "$LOG"
printf '%s\n' "${SUMMARY[@]}" | tee -a "$LOG"
exit $FAILED
