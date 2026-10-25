#!/usr/bin/env bash
# Re-runs every benchmark whose results include the `default` preset, after the default switched
# to tail-safe GeLU/SiLU (v0.3). Same flags as run_all.sh / run_network.sh; one session.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
log() { echo "[$(date +%H:%M:%S) load=$(cut -d' ' -f1 /proc/loadavg)] $*"; }
log "R4  accuracy sweep, all 8 modes"
$PY benchmarks/accuracy_sweep.py
log "R5  FSS modes (incl. default_lutonly ablation), 5 repeats"
$PY benchmarks/benchmark_fss_modes.py --repeats 5 --models bert_base,bert_large,gpt2_64,gpt2_128
log "WP-F network profiles"
bash benchmarks/run_network.sh
log "WP-M modern models"
$PY benchmarks/benchmark_fss_modes.py --modes default,wave_det,sigma_ext,curl,shaft \
    --models gemma3_270m,gemma2_2b,qwen3_06b,smollm2_135m,vit_b16,smollm2_135m_full \
    --skip-primitives --skip-sublayers --repeats 2 --out benchmarks/results/fss_modern_cpu.json
log "WP-0 ring sweep (default, sigma_ext; merged into ring_sweep.json)"
$PY benchmarks/ring_sweep.py --modes default,sigma_ext
log "Real weights (Qwen3, SmolLM2, ViT; Gemma once licensed)"
$PY benchmarks/real_weights.py --models qwen3_06b,smollm2_135m,vit_b16,gemma3_270m,gemma2_2b \
    --variants default,default_lutonly,wave_det,sigma,sigma_ext,curl,shaft,poly,crypten
log "done"
