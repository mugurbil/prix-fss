#!/usr/bin/env bash
# Measure 12-layer BERT-base (L=128) for PriX (spline, spline_prob, step,
# step_prob) alongside official unmodified external 2PC+dealer artifacts under
# identical Linux `tc netem` network profiles on CPU or CUDA GPU.
#
# Profiles (applied to `lo` via `sudo tc netem`, matching PriX paper links;
# `lo` egress is shared symmetrically by both directions, so aggregate qdisc
# rates are 2x per-direction limits):
#   local   no tc netem (loopback)
#   lan     delay 0.1ms rate 20gbit  (0.2 ms RTT, 10 Gbit/s per direction)
#   wan     delay 20ms  rate 200mbit (40 ms RTT, 100 Mbit/s per direction)
#
# Usage:
#   bash benchmarks/run_external_bert128.sh                     # CPU: local/lan/wan (PRIX_REPEATS=10, REPEATS=3)
#   DEVICE=cuda bash benchmarks/run_external_bert128.sh         # GPU: local/lan/wan
#   PROFILES="lan wan" bash benchmarks/run_external_bert128.sh
#   SIGMA_TMP_DIR=/scratch/tmp bash benchmarks/run_external_bert128.sh
#   SMOKE=1 bash benchmarks/run_external_bert128.sh             # fast sanity check
#
# Outputs into $OUT (default: benchmarks/results):
#   ext128_plaintext_<dev>_<hw>.json               (PyTorch + JAX FP32 plaintext)
#   ext128_prix_<profile>_<dev>_<hw>.json
#   ext128_prix_inline_<profile>_<dev>_<hw>.json  (when INCLUDE_PRIX_INLINE=1)
#   ext128_sigma_<profile>_cpu_<hw>.json          (DEVICE=cpu)
#   ext128_fss_gpu_<profile>_gpu_<hw>.json        (DEVICE=cuda: SIGMA + FuseFSS)
#   ext128_pytorch_<profile>_<dev>_<hw>.json      (Curl, SHAFT, CrypTen)
set -euo pipefail
ulimit -n 8192 2>/dev/null || true
cd "$(dirname "$0")/.."
ROOT="$PWD"

PY="${PY:-.venv/bin/python}"
DEVICE="${DEVICE:-cpu}"
if [[ "${GPU:-0}" == "1" ]]; then
  DEVICE="cuda"
fi
OUT_WAS_SET=0
[[ -n "${OUT:-}" ]] && OUT_WAS_SET=1
OUT="${OUT:-benchmarks/results}"
IFACE="${IFACE:-lo}"
NO_NETEM="${NO_NETEM:-0}"
NETEM_LIMIT="${NETEM_LIMIT:-100000}"
PRIX_VARIANTS="${PRIX_VARIANTS:-spline,spline_prob,step,step_prob}"
PYTORCH_SYSTEMS="${PYTORCH_SYSTEMS:-curl,shaft,crypten}"
PYTORCH_INLINE="${PYTORCH_INLINE:-0}"
PROFILES="${PROFILES:-local lan wan}"
REPEATS="${REPEATS:-3}"
PRIX_REPEATS="${PRIX_REPEATS:-10}"
WARMUP="${WARMUP:-1}"
SIGMA_TMP_DIR="${SIGMA_TMP_DIR:-}"
PRG="${PRG:---fss-prg auto --prng auto}"
PRIX_MODEL="${PRIX_MODEL:-bert_base_full}"
GPU_SEQ_LEN="${GPU_SEQ_LEN:-128}"
GPU_MODEL="${GPU_MODEL:-bert-base}"
SINGLE_GPU="${SINGLE_GPU:-0}"
INCLUDE_PRIX_INLINE="${INCLUDE_PRIX_INLINE:-0}"
SKIP_PLAINTEXT="${SKIP_PLAINTEXT:-0}"
SKIP_PRIX="${SKIP_PRIX:-0}"
SKIP_FSS="${SKIP_FSS:-0}"
SKIP_PYTORCH="${SKIP_PYTORCH:-0}"
PLAINTEXT_BACKENDS="${PLAINTEXT_BACKENDS:-pytorch,jax}"
IGNORE_LOAD="${IGNORE_LOAD:-}"
EXTRA="${EXTRA:-}"

if [[ "${SMOKE:-0}" == "1" ]]; then
  if [[ "$OUT_WAS_SET" == "0" ]]; then
    OUT="${SMOKE_OUT:-/tmp/prix_ext128_smoke}"
  fi
  PROFILES="${SMOKE_PROFILES:-local}"
  NO_NETEM=1
  REPEATS=1
  PRIX_REPEATS=1
  WARMUP=0
  PRIX_MODEL="bert_base_16"
  GPU_SEQ_LEN="16"
  IGNORE_LOAD="${IGNORE_LOAD:-1}"
  SIGMA_THREADS="${SIGMA_THREADS:-2}"
  PYTORCH_THREADS="${PYTORCH_THREADS:-2}"
  PLAINTEXT_WARMUP="${PLAINTEXT_WARMUP:-1}"
  PLAINTEXT_REPEATS="${PLAINTEXT_REPEATS:-3}"
else
  IGNORE_LOAD="${IGNORE_LOAD:-0}"
  export PRIX_LOAD_WAIT_S="${PRIX_LOAD_WAIT_S:-900}"
  PLAINTEXT_WARMUP="${PLAINTEXT_WARMUP:-5}"
  PLAINTEXT_REPEATS="${PLAINTEXT_REPEATS:-20}"
  if [[ "$DEVICE" == "cpu" && "$(uname -s)" == "Linux" ]]; then
    export PRIX_PIN_CORES="${PRIX_PIN_CORES:-1}"
    _nproc=$(nproc 2>/dev/null || echo 4)
    HALF_CORES=$(( _nproc / 2 ))
    (( HALF_CORES < 1 )) && HALF_CORES=1
    SIGMA_THREADS="${SIGMA_THREADS:-$HALF_CORES}"
    PYTORCH_THREADS="${PYTORCH_THREADS:-$HALF_CORES}"
  else
    SIGMA_THREADS="${SIGMA_THREADS:-4}"
    PYTORCH_THREADS="${PYTORCH_THREADS:-0}"
  fi
fi
PLAINTEXT_THREADS="${PLAINTEXT_THREADS:-$PYTORCH_THREADS}"

MAX_LOAD="${PRIX_MAX_LOAD:-2.0}"
if [[ "$IGNORE_LOAD" == "1" ]]; then
  PRIX_LOAD_ARGS=(--ignore-load)
else
  PRIX_LOAD_ARGS=(--max-load "$MAX_LOAD")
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
    NETEM_ACTIVE=0
    echo "[ext128] clearing tc netem on $IFACE"
    if sudo -n tc qdisc del dev "$IFACE" root 2>/dev/null; then
      return 0
    elif [[ -t 0 ]] && sudo tc qdisc del dev "$IFACE" root 2>/dev/null; then
      return 0
    else
      echo "[ext128] WARNING: failed to clear tc netem on $IFACE (sudo expired or non-interactive); run manually: sudo tc qdisc del dev $IFACE root" >&2
    fi
  fi
}
trap clear_netem EXIT
trap 'clear_netem; exit 130' INT
trap 'clear_netem; exit 143' TERM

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
      echo "[ext128] applying tc netem on $IFACE: delay 0.1ms rate 20gbit limit $NETEM_LIMIT (0.2 ms RTT, 10 Gbit/s/dir)"
      sudo tc qdisc replace dev "$IFACE" root netem delay 0.1ms rate 20gbit limit "$NETEM_LIMIT"
      ;;
    wan)
      echo "[ext128] applying tc netem on $IFACE: delay 20ms rate 200mbit limit $NETEM_LIMIT (40 ms RTT, 100 Mbit/s/dir)"
      sudo tc qdisc replace dev "$IFACE" root netem delay 20ms rate 200mbit limit "$NETEM_LIMIT"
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
  "$PY" - "$path" "$prof" "$rtt_measured" "$NO_NETEM" "$NETEM_LIMIT" <<'EOF'
import json, sys
path, prof, rtt_m, no_netem, limit_s = sys.argv[1:]
spec = {
    "local": (0.0, None, 0.0, None),
    "lan": (0.1, 10000.0, 0.2, "20gbit"),
    "wan": (20.0, 100.0, 40.0, "200mbit"),
}[prof]
lat, bw, rtt, lo_rate = spec
shaped = prof != "local" and no_netem != "1"
prof_d = {
    "name": prof,
    "latency_ms": lat,
    "bandwidth_mbps": bw,
    "bandwidth_mbps_per_dir": bw,
    "lo_aggregate_rate": lo_rate if shaped else None,
    "netem_limit": int(limit_s) if shaped else None,
    "rtt_ms": rtt,
    "measured_rtt_ms": float(rtt_m) if rtt_m else None,
    "method": (
        "Linux tc netem on lo" if shaped else "loopback (no shaping)"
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

# 0. Plaintext FP32 baselines (PyTorch + JAX) — independent of network profile.
if [[ "$SKIP_PLAINTEXT" != "1" ]]; then
  PLAIN_OUT="$OUT/ext128_plaintext_${DEV_TAG}_${HW_SLUG}.json"
  PLAIN_ARGS=(
    --backends "$PLAINTEXT_BACKENDS"
    --model "$PRIX_MODEL"
    --device "$DEVICE"
    --warmup "$PLAINTEXT_WARMUP"
    --repeats "$PLAINTEXT_REPEATS"
    --threads "$PLAINTEXT_THREADS"
    --out "$PLAIN_OUT"
  )
  if [[ "${SMOKE:-0}" == "1" ]]; then
    PLAIN_ARGS+=(--smoke)
  fi
  if [[ "$IGNORE_LOAD" == "1" ]]; then
    PLAIN_ARGS+=(--ignore-load)
  else
    PLAIN_ARGS+=(--max-load "$MAX_LOAD")
  fi
  PYTHONPATH=. "$PY" benchmarks/benchmark_plaintext_bert128.py "${PLAIN_ARGS[@]}"
fi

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
        --repeats "$PRIX_REPEATS" \
        --online-only \
        "${PRIX_LOAD_ARGS[@]}" \
        $PRG $EXTRA \
        --out "$PRIX_OUT"
    stamp_net_profile "$PRIX_OUT" "$prof" "$RTT_MS"
    if [[ "$INCLUDE_PRIX_INLINE" == "1" ]]; then
      PRIX_IN_OUT="$OUT/ext128_prix_inline_${prof}_${DEV_TAG}_${HW_SLUG}.json"
      PRIX_NET_LATENCY_MS="" PRIX_NET_BANDWIDTH_MBPS="" PYTHONPATH=. \
        "$PY" benchmarks/benchmark_fss_modes.py \
          --device "$DEVICE" \
          --modes "$PRIX_VARIANTS" \
          --models "$PRIX_MODEL" \
          --skip-primitives --skip-sublayers \
          --repeats "$PRIX_REPEATS" \
          "${PRIX_LOAD_ARGS[@]}" \
          $PRG $EXTRA \
          --out "$PRIX_IN_OUT"
      stamp_net_profile "$PRIX_IN_OUT" "$prof" "$RTT_MS"
    fi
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
      if [[ "$IGNORE_LOAD" == "1" ]]; then
        SIGMA_ARGS+=(--max-load 0)
      else
        SIGMA_ARGS+=(--max-load "$MAX_LOAD")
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
    if [[ "$PYTORCH_INLINE" == "1" ]]; then
      PT_ARGS+=(--inline)
    fi
    if [[ "${SMOKE:-0}" == "1" ]]; then
      PT_ARGS+=(--smoke)
    fi
    if [[ "$IGNORE_LOAD" == "1" ]]; then
      PT_ARGS+=(--ignore-load)
    else
      PT_ARGS+=(--max-load "$MAX_LOAD")
    fi
    PYTHONPATH=. "$PY" benchmarks/benchmark_external_bert128.py "${PT_ARGS[@]}"
    stamp_net_profile "$PT_OUT" "$prof" "$RTT_MS"
  fi
done

clear_netem
echo "[ext128] done! Generate tables and figure with:"
echo "  PYTHONPATH=. $PY benchmarks/make_tables.py"
echo "  $PY benchmarks/plot_paper.py"
