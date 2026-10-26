#!/usr/bin/env bash
# Copyright (c) Mehmet Ugurbil.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
#
# One quiet-host session that re-measures every CPU number behind the docs and the paper, after
# the pre-release audit (faithful SIGMA truncation, causal-mask fix, online-only timing). Runs
# sequentially; each step logs the host load. Nothing else should run on the host meanwhile.
#
# Usage:  CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_night.sh [tag]
#         STEPS="fss net" bash benchmarks/run_night.sh      # a subset
# GPU / TPU numbers come from the Colab notebooks in examples/ (see docs/benchmarks.md).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
TAG=${1:-cpu_$(hostname -s)}
RES=benchmarks/results
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/tmp/prix_jax_cache}
STEPS=${STEPS:-"crypten fss fss_online ablation net modern real attribution accuracy ring prg training moe tables"}
log() { echo "[$(date +%H:%M:%S) load=$(cut -d' ' -f1 /proc/loadavg)] $*"; }
run() { log "START $1"; shift; "$@" || log "FAILED (exit $?)"; }
has() { [[ " $STEPS " == *" $1 "* ]]; }

if has crypten; then
  : "${CRYPTEN_ROOT:?set CRYPTEN_ROOT to a jimouris/curl checkout}"
  # Controlled CPU re-run (pre-declared to replace the 56a6672 session): rotating framework order per mode.
  run "R1 PriX vs CrypTen, rotated order, 5 modes, 5 repeats" \
    $PY benchmarks/benchmark_prix_vs_crypten.py --framework rotate --device cpu --crypten-root "$CRYPTEN_ROOT" \
      --repeats 5 --llm-repeats 5 --comm-stats --out "$RES/${TAG}.json" --overwrite
  run "R3 transports (gloo, shm)" bash -c "
    $PY benchmarks/benchmark_prix_vs_crypten.py --framework prix --device cpu --crypten-root '$CRYPTEN_ROOT' \
      --repeats 5 --llm-repeats 5 --comm-stats --prix-transport gloo --out '$RES/${TAG}.json' &&
    $PY benchmarks/benchmark_prix_vs_crypten.py --framework prix --device cpu --crypten-root '$CRYPTEN_ROOT' \
      --repeats 5 --llm-repeats 5 --comm-stats --prix-transport shm --out '$RES/${TAG}.json' &&
    $PY benchmarks/transport_ablation.py '$RES/${TAG}.json' --fig docs/figures/transport_ablation"
fi
has fss && run "R5 FSS modes, inline dealer (totals)" \
  $PY benchmarks/benchmark_fss_modes.py --repeats 5 --models bert_base,bert_large,gpt2_64,gpt2_128
has fss_online && run "R5b FSS modes, online phase only" \
  $PY benchmarks/benchmark_fss_modes.py --repeats 5 --models bert_base,bert_large,gpt2_64,gpt2_128 --online-only \
    --out "$RES/fss_modes_cpu_online.json"
has ablation && run "R6 truncation x indexing ablation" \
  $PY benchmarks/benchmark_fss_modes.py --ablation --repeats 5 --models bert_base,bert_large,gpt2_64
has net && run "WP-F emulated local / LAN / WAN" bash benchmarks/run_network.sh
has modern && run "WP-M modern blocks (random weights)" \
  $PY benchmarks/benchmark_fss_modes.py --modes default,wave_det,sigma_ext,curl,shaft \
    --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full \
    --skip-primitives --skip-sublayers --repeats 2 --out "$RES/fss_modern_cpu.json"
has real && run "WP-M real checkpoints, every mode (incl. fixed crypten) + Moonlight MoE" bash -c "
  $PY benchmarks/real_weights.py --out '$RES/real_weights_cpu.json' &&
  $PY benchmarks/real_weights.py --models moonlight_16b --layers 1 --seq 32 \
      --variants default,sigma_ext,curl,crypten --out '$RES/real_weights_moe_cpu.json'"
has attribution && run "real-weight failure attribution" bash -c "
  $PY benchmarks/real_weights_attribution.py && $PY benchmarks/real_weights_attribution.py --gemma &&
  $PY benchmarks/real_weights_attribution.py --sigma-gemma2"
has accuracy && run "R4 accuracy sweep" $PY benchmarks/accuracy_sweep.py
has ring && run "WP-0 ring sweep" $PY benchmarks/ring_sweep.py --modes default,sigma_ext
has prg && run "PRG cost: SplitMix64 vs ChaCha 8/12/20" bash -c "
  $PY benchmarks/benchmark_fss_modes.py --modes default,sigma,wave_det --models bert_base --repeats 3 \
      --fss-prg splitmix64 --out '$RES/fss_prg_cost_cpu_splitmix64.json' || exit 1
  for r in 8 12 20; do $PY benchmarks/benchmark_fss_modes.py --modes default,sigma,wave_det --models bert_base \
      --repeats 3 --fss-prg chacha --fss-prg-rounds \$r --out '$RES/fss_prg_cost_cpu_chacha'\$r'.json' || exit 1; done"
has training && run "private training vs CrypTen" \
  $PY benchmarks/benchmark_training.py ${CRYPTEN_ROOT:+--crypten-root "$CRYPTEN_ROOT"} --out "$RES/training_cpu.json"
has moe && run "MoE routing: oblivious vs revealed, pairwise vs argmax top-k (Moonlight shapes)" bash -c "
  for r in oblivious revealed; do for k in pairwise argmax; do
    $PY benchmarks/benchmark_fss_modes.py --modes default --models moonlight_moe --skip-primitives --skip-sublayers \
      --repeats 2 --online-only --moe-routing \$r --topk-method \$k --out '$RES/moe_'\$r'_'\$k'_cpu.json' || exit 1
  done; done"
has tables && run "regenerate tables and figures" bash -c "
  $PY benchmarks/make_tables.py && $PY benchmarks/plot_results.py --cpu '$RES/${TAG}.json'"
log "done"
