#!/usr/bin/env bash
# Re-runs every CPU benchmark behind the paper / README / docs tables, sequentially, with provenance.
# GPU numbers come from the Colab notebooks (examples/05_prix_vs_crypten_gpu.ipynb, examples/06_fss_modes_gpu.ipynb).
#
# Usage:  CRYPTEN_ROOT=/path/to/jimouris/curl bash benchmarks/run_all.sh [results_tag]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
TAG=${1:-cpu_$(hostname -s)}
CRYPTEN_ROOT=${CRYPTEN_ROOT:?set CRYPTEN_ROOT to a jimouris/curl checkout}
OUT=benchmarks/results/${TAG}.json
export JAX_PLATFORMS=${JAX_PLATFORMS:-cpu}
log() { echo "[$(date +%H:%M:%S) load=$(cut -d' ' -f1 /proc/loadavg)] $*"; }

log "R1  PriX vs CrypTen, 5 modes, both frameworks, 5 repeats, comm stats -> $OUT"
$PY benchmarks/benchmark_prix_vs_crypten.py --device cpu --crypten-root "$CRYPTEN_ROOT" \
    --repeats 5 --llm-repeats 5 --comm-stats --prix-online-only --out "$OUT" --overwrite
log "R4  accuracy sweep, every preset plus the puma variant (accuracy_sweep.DEFAULT_MODES)"
$PY benchmarks/accuracy_sweep.py
log "R5  FSS modes (benchmark_fss_modes.MAIN_VARIANTS: default, fss, wave, sigma, fusefss, curl, shaft), 5 repeats"
$PY benchmarks/benchmark_fss_modes.py --repeats 5 --models bert_base,bert_large,gpt2_64,gpt2_128
log "R6  truncation x indexing ablation of 2-round Wave"
$PY benchmarks/benchmark_fss_modes.py --ablation --repeats 5 --models bert_base,bert_large,gpt2_64
log "R8  figures"
$PY benchmarks/plot_results.py --cpu "$OUT"
log "done"
