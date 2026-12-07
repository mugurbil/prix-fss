#!/usr/bin/env bash
# Plan WP-F: price the round counts. Runs the main FSS-mode variants (one BERT-base block,
# L = 128 [bert_base], 2 parties, simulated dealer) with `--online-only` (pre-recorded
# correlated-randomness replay) under emulated network profiles using the TCP transport's
# built-in receive-side emulation (PRIX_NET_LATENCY_MS one-way delay, PRIX_NET_BANDWIDTH_MBPS
# per direction; per frame, no TCP slow start or loss -- validate once against `tc netem` on
# two hosts, see run_studies.sh multihost).
#
# Profiles (one-way latency / bandwidth):
#   local    loopback, no emulation
#   lan      0.1 ms / 10 Gbit/s   (0.2 ms RTT; prix.communicator "lan" profile, the paper's LAN)
#   lan1g    0.5 ms / 1 Gbit/s    (1 ms RTT; a slower LAN for comparison)
#   wan      20 ms / 100 Mbit/s   (40 ms RTT)
# `--online-only` isolates online compute + link transfer from inline PRG generation jitter;
# `key_transfer_s*` reports the time a real dealer needs to ship one party's keys (NOT in time_s).
#
#   bash benchmarks/run_network.sh                    # paper profiles (local, lan, wan) on CPU
#   DEVICE=cuda bash benchmarks/run_network.sh        # paper profiles on GPU
#   PROFILES="wan" bash benchmarks/run_network.sh
#   SMOKE=1 bash benchmarks/run_network.sh            # < 5 min sanity run
#
# Writes benchmarks/results/fss_net_<profile>_<dev>_<hw>.json (one file per profile).
set -euo pipefail
ulimit -n 8192 2>/dev/null || true
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=${OUT:-benchmarks/results}
DEVICE="${DEVICE:-cpu}"
[[ "${GPU:-0}" == "1" ]] && DEVICE="cuda"
VARIANTS=${VARIANTS:-spline,wave,grotto,sigma,fusefss,step,curl,shaft,poly,crypten,spline_prob,wave_prob,grotto_prob,sigma_prob,fusefss_prob,step_prob,curl_prob,shaft_prob,poly_prob,crypten_prob}
PROFILES=${PROFILES:-local lan wan}
REPEATS=${REPEATS:-10}
MODELS=${MODELS:-bert_base}
PRG=${PRG:-"--fss-prg auto --prng auto"}
EXTRA=${EXTRA:-}
if [[ "${SMOKE:-0}" == "1" ]]; then
  VARIANTS=${SMOKE_VARIANTS:-spline}; PROFILES=${SMOKE_PROFILES:-local wan}; REPEATS=2; MODELS=bert_base_16
  EXTRA="$EXTRA --ignore-load"
fi
mkdir -p "$OUT"
CPU=$(PYTHONPATH=. "$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.cpu_slug())")
DEV_TAG="cpu"
HW_SLUG="$CPU"
if [[ "$DEVICE" == "cuda" ]]; then
  DEV_TAG="gpu"
  HW_SLUG="$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.gpu_slug('cuda'))")"
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cuda,cpu}"
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
elif [[ "$DEVICE" == "rocm" ]]; then
  DEV_TAG="gpu"
  HW_SLUG="$("$PY" -c "import sys; sys.path.insert(0, 'benchmarks'); import provenance; print(provenance.gpu_slug('rocm'))")"
  export JAX_PLATFORMS="${JAX_PLATFORMS:-rocm,cpu}"
  export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
  if [[ -z "${XLA_PYTHON_CLIENT_ALLOCATOR:-}" || "${XLA_PYTHON_CLIENT_ALLOCATOR}" == "cuda_async" ]]; then
    export XLA_PYTHON_CLIENT_ALLOCATOR="default"
  fi
elif [[ "$DEVICE" == "tpu" ]]; then
  DEV_TAG="tpu"
  HW_SLUG="${TPU_SLUG:-tpu}"
  unset JAX_PLATFORMS
elif [[ "$DEVICE" == "metal" || "$DEVICE" == "mps" ]]; then
  DEV_TAG="metal"
  HW_SLUG="${METAL_SLUG:-$CPU}"
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  export PRIX_DEVICE="metal"
elif [[ "$DEVICE" == "accelerate" ]]; then
  DEV_TAG="accelerate"
  HW_SLUG="${ACCELERATE_SLUG:-$CPU}"
  export JAX_PLATFORMS="${JAX_PLATFORMS:-cpu}"
  export PRIX_MATMUL_IMPL="accelerate"
else
  export JAX_PLATFORMS="cpu"
fi
RUN_DEV="$DEVICE"
[[ "$DEVICE" == "accelerate" ]] && RUN_DEV="cpu"

# One-way latency (ms) and bandwidth (Mbit/s) per profile; empty = no emulation.
# (A case statement rather than an associative array keeps bash 3.2, macOS's /bin/bash, working.)
_lat() { case "$1" in lan) echo 0.1;; lan1g) echo 0.5;; wan) echo 20;; local) echo "";; *) echo "unknown profile: $1" >&2; return 1;; esac; }
_bw() { case "$1" in lan) echo 10000;; lan1g) echo 1000;; wan) echo 100;; local) echo "";; *) echo "unknown profile: $1" >&2; return 1;; esac; }

_loadavg() {
  if [[ -r /proc/loadavg ]]; then
    cut -d' ' -f1 /proc/loadavg
  elif command -v sysctl >/dev/null 2>&1 && sysctl -n vm.loadavg >/dev/null 2>&1; then
    sysctl -n vm.loadavg | tr -d '{}' | awk '{print $1}'
  else
    uptime | sed -E 's/.*load averages?: *//' | tr -d ',' | awk '{print $1}'
  fi
}

for p in $PROFILES; do
  lat="$(_lat "$p")"; bw="$(_bw "$p")"
  f="$OUT/fss_net_${p}_${DEV_TAG}_${HW_SLUG}.json"
  echo "=== profile $p ($DEV_TAG): latency=${lat:-0} ms, bandwidth=${bw:-inf} Mbps (load $(_loadavg))"
  PRIX_NET_LATENCY_MS="$lat" PRIX_NET_BANDWIDTH_MBPS="$bw" PYTHONPATH=. \
    $PY benchmarks/benchmark_fss_modes.py --device "$RUN_DEV" --modes "$VARIANTS" --models "$MODELS" \
      --skip-primitives --skip-sublayers --repeats "$REPEATS" --online-only ${PRIX_MAX_LOAD:+--max-load "$PRIX_MAX_LOAD"} $PRG $EXTRA --out "$f"
  $PY - "$f" "$p" "${lat:-0}" "${bw:-0}" <<'EOF'
import json, sys
path, prof, lat, bw = sys.argv[1:]
d = json.load(open(path))
prof_d = {"name": prof, "latency_ms": float(lat or 0), "bandwidth_mbps": float(bw or 0) or None, "rtt_ms": 2 * float(lat or 0),
          "method": "PriX TCP transport receive-side emulation (prix/communicator/tcp_communicator.py)"}
d["_env"]["net_profile"] = prof_d
for k, v in d.items():
    if not k.startswith("_") and isinstance(v, dict) and "_env" in v:
        v["_env"]["net_profile"] = prof_d
json.dump(d, open(path, "w"), indent=2)
EOF
done
