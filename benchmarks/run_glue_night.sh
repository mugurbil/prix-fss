#!/usr/bin/env bash
# Unattended overnight GLUE + Vision full-model accuracy and 12-layer error trajectory suite.
# Writes incremental results after every (model, preset) run to benchmarks/results/glue_cpu.json.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

DEFAULT_PY="$ROOT/.venv/bin/python3"
if [[ ! -x "$DEFAULT_PY" ]]; then
  DEFAULT_PY="/usr/local/google/home/ugurbil/.gemini/jetski/scratch/prix/.venv/bin/python3"
fi
PY="${PY:-$DEFAULT_PY}"
export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
OUT="${OUT:-$ROOT/benchmarks/results/glue_cpu.json}"

echo "=================================================================="
echo "PriX Overnight Downstream Task & 12-Layer Error Trajectory Suite"
echo "Started at: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Output JSON: $OUT"
echo "=================================================================="

# Stage 1 (~5 min): bert-tiny (2 layers) on the FULL SST-2 validation split (872 examples) across all 8 presets
echo ""
echo "[Stage 1/4] bert-tiny on full SST-2 validation set (872 examples, all 8 presets)..."
"$PY" benchmarks/benchmark_glue.py \
  --models bert_tiny_sst2 \
  --variants default,wave_det,sigma,sigma_ext,curl,shaft,poly,crypten \
  --max-samples 0 \
  --batch-size 32 \
  --seq-len 64 \
  --out "$OUT"

# Stage 2 (~30 min): 12-layer bert-base-uncased on 128-example validation slices of SST-2, MRPC, MNLI across all 8 presets
echo ""
echo "[Stage 2/4] 12-layer bert-base-uncased on SST-2, MRPC, and MNLI (128 examples, all 8 presets + 12-layer drift)..."
"$PY" benchmarks/benchmark_glue.py \
  --models bert_base_sst2,bert_base_mrpc,bert_base_mnli \
  --variants default,wave_det,sigma,sigma_ext,curl,shaft,poly,crypten \
  --max-samples 128 \
  --batch-size 16 \
  --seq-len 64 \
  --out "$OUT"

# Stage 3 (~30 min): Full 12-layer ViT-B/16 image classification (64 images, 197 patches, all 8 presets)
echo ""
echo "[Stage 3/4] Full 12-layer ViT-B/16 classification (64 images, 197 patches, all 8 presets)..."
"$PY" benchmarks/benchmark_glue.py \
  --models vit_b16 \
  --variants default,wave_det,sigma,sigma_ext,curl,shaft,poly,crypten \
  --max-samples 64 \
  --batch-size 8 \
  --out "$OUT"

# Stage 4 (~2 hr): Full SST-2 (872 examples) and Full MRPC (408 pairs) on 12-layer bert-base-uncased for non-diverging modes
echo ""
echo "[Stage 4/4] Full SST-2 (872) and Full MRPC (408) on 12-layer bert-base-uncased..."
"$PY" benchmarks/benchmark_glue.py \
  --models bert_base_sst2,bert_base_mrpc \
  --variants default,wave_det,sigma_ext,poly,crypten \
  --max-samples 0 \
  --batch-size 16 \
  --seq-len 64 \
  --out "$OUT"

echo ""
echo "=================================================================="
echo "Overnight GLUE + ViT Suite Completed at: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
echo "Results saved to: $OUT"
echo "=================================================================="
