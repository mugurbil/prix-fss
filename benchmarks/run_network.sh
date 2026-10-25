#!/usr/bin/env bash
# Plan WP-F: price the round counts. Runs the main FSS-mode variants (one BERT-base block,
# L = 128, 2 parties) under emulated network profiles using the TCP transport's built-in
# emulation (PRIX_NET_LATENCY_MS one-way delay, PRIX_NET_BANDWIDTH_MBPS per direction).
#
#   bash benchmarks/run_network.sh            # all profiles
#   PROFILES="wan" bash benchmarks/run_network.sh
#
# Writes benchmarks/results/fss_net_<profile>_cpu.json (one file per profile).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
OUT=benchmarks/results
VARIANTS=${VARIANTS:-default,wave_det,wave_sigma_tr,sigma_ext,curl,shaft}
PROFILES=${PROFILES:-local lan wan}
REPEATS=${REPEATS:-3}

declare -A LAT=([local]="" [lan]="0.5" [wan]="20")
declare -A BW=([local]="" [lan]="1000" [wan]="100")

for p in $PROFILES; do
  echo "=== profile $p: latency=${LAT[$p]:-0} ms, bandwidth=${BW[$p]:-inf} Mbps (load $(cut -d' ' -f1 /proc/loadavg))"
  PRIX_NET_LATENCY_MS="${LAT[$p]}" PRIX_NET_BANDWIDTH_MBPS="${BW[$p]}" JAX_PLATFORMS=cpu \
    $PY benchmarks/benchmark_fss_modes.py --modes "$VARIANTS" --models bert_base \
      --skip-primitives --skip-sublayers --repeats "$REPEATS" \
      --out "$OUT/fss_net_${p}_cpu.json"
  $PY - "$OUT/fss_net_${p}_cpu.json" "$p" "${LAT[$p]:-0}" "${BW[$p]:-0}" <<'EOF'
import json, sys
path, prof, lat, bw = sys.argv[1:]
d = json.load(open(path))
d["_env"]["net_profile"] = {"name": prof, "latency_ms": float(lat or 0), "bandwidth_mbps": float(bw or 0) or None,
                            "method": "PriX TCP transport receive-side emulation (prix/communicator/tcp_communicator.py)"}
json.dump(d, open(path, "w"), indent=2)
EOF
done
