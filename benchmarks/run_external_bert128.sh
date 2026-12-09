#!/usr/bin/env bash
# Measure 12-layer BERT-base (L=128) for PriX (spline, spline_prob, step,
# step_prob) alongside official unmodified external 2PC+dealer artifacts under
# identical Linux `tc netem` network profiles on CPU or CUDA GPU.
#
# Profiles (applied to `lo` via `sudo tc netem`, matching PriX paper links):
#   local   no tc netem (loopback)
#   lan     delay 0.1ms rate 10gbit   (0.2 ms RTT, 10 Gbit/s)
#   wan     delay 20ms  rate 100mbit  (40 ms RTT, 100 Mbit/s)
#
# Usage:
#   bash benchmarks/run_external_bert128.sh                     # CPU: local/lan/wan
#   DEVICE=cuda bash benchmarks/run_external_bert128.sh         # GPU: local/lan/wan
#   PROFILES="lan wan" bash benchmarks/run_external_bert128.sh
#   SIGMA_TMP_DIR=/scratch/tmp bash benchmarks/run_external_bert128.sh
#   SMOKE=1 bash benchmarks/run_external_bert128.sh             # fast sanity check
#
# Outputs into $OUT (default: benchmarks/results):
#   ext128_prix_<profile>_<dev>_<hw>.json
#   ext128_sigma_<profile>_cpu_<hw>.json       (DEVICE=cpu)
#   ext128_fss_gpu_<profile>_gpu_<hw>.json     (DEVICE=cuda: SIGMA + FuseFSS)
#   ext128_pytorch_<profile>_<dev>_<hw>.json   (Curl, SHAFT, CrypTen)
set -euo pipefail
ulimit -n 8192 2>/dev/null || true
cd "$(dirname "$0")/.."
ROOT="$PWD"

PY="${PY:-.venv/bin/python}"
DEVICE="${DEVICE:-cpu}"
if [[ "${GPU:-0}" == "1" ]]; then
  DEVICE="cuda"
fi
OUT="${OUT:-benchmarks/results}"
IFACE="${IFACE:-lo}"
NO_NETEM="${NO_NETEM:-0}"
PRIX_VARIANTS="${PRIX_VARIANTS:-spline,spline_prob,step,step_prob}"
PYTORCH_SYSTEMS="${PYTORCH_SYSTEMS:-curl,shaft,crypten}"
PROFILES="${PROFILES:-local lan wan}"
REPEATS="${REPEATS:-3}"
WARMUP="${WARMUP:-1}"
SIGMA_THREADS="${SIGMA_THREADS:-4}"
SIGMA_TMP_DIR="${SIGMA_TMP_DIR:-}"
PYTORCH_THREADS="${PYTORCH_THREADS:-0}"
PRG="${PRG:---fss-prg auto --prng auto}"
PRIX_MODEL="${PRIX_MODEL:-bert_base_full}"
GPU_SEQ_LEN="${GPU_SEQ_LEN:-128}"
GPU_MODEL="${GPU_MODEL:-bert-base}"
SINGLE_GPU="${SINGLE_GPU:-0}"
SKIP_PRIX="${SKIP_PRIX:-0}"
SKIP_FSS="${SKIP_FSS:-0}"
SKIP_PYTORCH="${SKIP_PYTORCH:-0}"
EXTRA="${EXTRA:-}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  OUT="${SMOKE_OUT:-/tmp/prix_ext128_smoke}"
  PROFILES="${SMOKE_PROFILES:-local}"
  NO_NETEM=1
  REPEATS=1
  WARMUP=0
  PRIX_MODEL="bert_base_16"
  GPU_SEQ_LEN="16"
  EXTRA="$EXTRA --ignore-load"
fi

mkdir -p "$OUT"

CPU_SLUG=$(PYTHONPATH=. "$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.cpu_slug())")
if [[ "$DEVICE" == "cuda" ]]; then
  DEV_TAG="gpu"
  HW_SLUG=$(PYTHONPATH=. "$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.gpu_slug('cuda'))")
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
else
  DEV_TAG="cpu"
  HW_SLUG="$CPU_SLUG"
  export JAX_PLATFORMS="cpu"
fi

NETEM_ACTIVE=0
clear_netem() {
  if [[ "$NETEM_ACTIVE" == "1" ]]; then
    echo "[ext128] clearing tc netem on $IFACE"
    sudo tc qdisc del dev "$IFACE" root 2>/dev/null || true
    NETEM_ACTIVE=0
  fi
}
trap clear_netem EXIT

apply_netem() {
  local prof="$1"
  clear_netem
  if [[ "$prof" == "local" || "$NO_NETEM" == "1" ]]; then
    return 0
  fi
  if [[ "$(uname -s)" != "Linux" ]]; then
    echo "[ext128] ERROR: tc netem requires Linux (set NO_NETEM=1 or PROFILES=local)" >&2
    return 1
  fi
  case "$prof" in
    lan)
      echo "[ext128] applying tc netem on $IFACE: delay 0.1ms rate 10gbit (0.2 ms RTT)"
      sudo tc qdisc replace dev "$IFACE" root netem delay 0.1ms rate 10gbit
      ;;
    wan)
      echo "[ext128] applying tc netem on $IFACE: delay 20ms rate 100mbit (40 ms RTT)"
      sudo tc qdisc replace dev "$IFACE" root netem delay 20ms rate 100mbit
      ;;
    *)
      echo "[ext128] unknown profile: $prof" >&2
      return 1
      ;;
  esac
  NETEM_ACTIVE=1
}

measure_rtt_ms() {
  if ! command -v ping >/dev/null 2>&1; then
    echo ""
    return 0
  fi
  ping -c 5 -i 0.2 127.0.0.1 2>/dev/null | awk -F'/' '/rtt|round-trip/ {print $5}' || true
}

stamp_net_profile() {
  local path="$1" prof="$2" rtt_measured="$3"
  [[ -f "$path" ]] || return 0
  "$PY" - "$path" "$prof" "$rtt_measured" "$NO_NETEM" <<'EOF'
import json, sys
path, prof, rtt_m, no_netem = sys.argv[1:]
spec = {
    "local": (0.0, None, 0.0),
    "lan": (0.1, 10000.0, 0.2),
    "wan": (20.0, 100.0, 40.0),
}[prof]
lat, bw, rtt = spec
prof_d = {
    "name": prof,
    "latency_ms": lat,
    "bandwidth_mbps": bw,
    "rtt_ms": rtt,
    "measured_rtt_ms": float(rtt_m) if rtt_m else None,
    "method": (
        "loopback (no shaping)"
        if (prof == "local" or no_netem == "1")
        else "Linux tc netem on lo"
    ),
}
with open(path) as f:
    d = json.load(f)
if isinstance(d.get("_env"), dict):
    d["_env"]["net_profile"] = prof_d
if isinstance(d.get("_meta"), dict):
    d["_meta"]["net_profile"] = prof_d
if isinstance(d.get("meta"), dict):
    d["meta"]["net_profile"] = prof_d
for k, v in d.items():
    if not k.startswith("_") and isinstance(v, dict) and isinstance(v.get("_env"), dict):
        v["_env"]["net_profile"] = prof_d
with open(path, "w") as f:
    json.dump(d, f, indent=2)
EOF
}

# Ensure external artifacts are present before shaping network.
if [[ "$SKIP_FSS" != "1" ]]; then
  if [[ "$DEVICE" == "cpu" ]]; then
    SB="$ROOT/baselines/third_party/sigma-cpu-build/bench_sigma_cpu"
    [[ -x "$SB" ]] || bash baselines/sigma/setup_cpu.sh
  else
    FB_V="$ROOT/baselines/third_party/FuseFSS/build/gpu_mpc_vendor/sigma"
    FB_U="$ROOT/baselines/third_party/FuseFSS/build/gpu_mpc_upstream/sigma"
    if [[ ! -x "$FB_V" || ! -x "$FB_U" ]]; then
      bash baselines/fusefss/setup_cuda.sh
    fi
  fi
fi
if [[ "$SKIP_PYTORCH" != "1" ]]; then
  if [[ ! -d "$ROOT/baselines/third_party/curl" || ! -d "$ROOT/baselines/third_party/shaft" ]]; then
    ( source "$ROOT/baselines/common/env.sh" && clone_pytorch_baselines )
  fi
fi

# Warm/build shared benchmark checkpoint BEFORE turning on tc netem (so HF
# downloads / local cache builds are never delayed by WAN shaping).
PYTHONPATH=. "$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import model_registry as r; r.ensure_benchmark_checkpoints(['$PRIX_MODEL'])"

for prof in $PROFILES; do
  echo "================================================================"
  echo "[ext128] profile=$prof device=$DEVICE ($DEV_TAG/$HW_SLUG) model=$PRIX_MODEL"
  echo "================================================================"
  apply_netem "$prof"
  RTT_MS="$(measure_rtt_ms)"
  echo "[ext128] measured loopback RTT: ${RTT_MS:-n/a} ms"

  # 1. PriX (spline, spline_prob, step, step_prob) — NO PriX-side netem
  if [[ "$SKIP_PRIX" != "1" ]]; then
    PRIX_OUT="$OUT/ext128_prix_${prof}_${DEV_TAG}_${HW_SLUG}.json"
    PRIX_NET_LATENCY_MS="" PRIX_NET_BANDWIDTH_MBPS="" PYTHONPATH=. \
      "$PY" benchmarks/benchmark_fss_modes.py \
        --device "$DEVICE" \
        --modes "$PRIX_VARIANTS" \
        --models "$PRIX_MODEL" \
        --skip-primitives --skip-sublayers \
        --repeats "$REPEATS" \
        --online-only \
        ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} \
        $PRG $EXTRA \
        --out "$PRIX_OUT"
    stamp_net_profile "$PRIX_OUT" "$prof" "$RTT_MS"
  fi

  # 2. Official FSS C++/CUDA artifacts (SIGMA CPU, or SIGMA + FuseFSS CUDA)
  if [[ "$SKIP_FSS" != "1" ]]; then
    if [[ "$DEVICE" == "cpu" ]]; then
      SIGMA_OUT="$OUT/ext128_sigma_${prof}_cpu_${HW_SLUG}.json"
      SIGMA_ARGS=(
        --models "$PRIX_MODEL"
        --skip-primitives --skip-sublayers
        --warmup "$WARMUP"
        --repeats "$REPEATS"
        --threads "$SIGMA_THREADS"
        --out "$SIGMA_OUT"
      )
      if [[ -n "$SIGMA_TMP_DIR" ]]; then
        SIGMA_ARGS+=(--tmp-dir "$SIGMA_TMP_DIR")
      fi
      if [[ "${SMOKE:-0}" != "1" && -n "${PRIX_MAX_LOAD:-}" ]]; then
        SIGMA_ARGS+=(--max-load "$PRIX_MAX_LOAD")
      fi
      PYTHONPATH=. "$PY" baselines/sigma/run_sigma_cpu.py "${SIGMA_ARGS[@]}"
      stamp_net_profile "$SIGMA_OUT" "$prof" "$RTT_MS"
    else
      FSS_GPU_OUT="$OUT/ext128_fss_gpu_${prof}_gpu_${HW_SLUG}.json"
      GPU_ARGS=(
        --variants sigma,fusefss
        --models "$GPU_MODEL"
        --seq-len "$GPU_SEQ_LEN"
        --repeats "$REPEATS"
        --skip-gate-bench
        --netem ""
        --out "$FSS_GPU_OUT"
      )
      if [[ "$SINGLE_GPU" == "1" ]]; then
        GPU_ARGS+=(--single-gpu)
      fi
      PYTHONPATH=. "$PY" baselines/fusefss/launch_fusefss_gpu.py "${GPU_ARGS[@]}"
      stamp_net_profile "$FSS_GPU_OUT" "$prof" "$RTT_MS"
    fi
  fi

  # 3. Official PyTorch artifacts (Curl, SHAFT, CrypTen)
  if [[ "$SKIP_PYTORCH" != "1" ]]; then
    PT_OUT="$OUT/ext128_pytorch_${prof}_${DEV_TAG}_${HW_SLUG}.json"
    PT_ARGS=(
      --systems "$PYTORCH_SYSTEMS"
      --model "$PRIX_MODEL"
      --device "$DEVICE"
      --warmup "$WARMUP"
      --repeats "$REPEATS"
      --threads "$PYTORCH_THREADS"
      --out "$PT_OUT"
    )
    if [[ "$SINGLE_GPU" == "1" ]]; then
      PT_ARGS+=(--single-gpu)
    fi
    if [[ "${SMOKE:-0}" == "1" ]]; then
      PT_ARGS+=(--smoke)
    fi
    if [[ -n "${PRIX_MAX_LOAD:-}" ]]; then
      PT_ARGS+=(--max-load "$PRIX_MAX_LOAD")
    fi
    PYTHONPATH=. "$PY" benchmarks/benchmark_external_bert128.py "${PT_ARGS[@]}"
    stamp_net_profile "$PT_OUT" "$prof" "$RTT_MS"
  fi
done

clear_netem
echo "[ext128] done! Generate figure with:"
echo "  $PY benchmarks/plot_paper.py"
