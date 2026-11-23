#!/usr/bin/env bash
# Launch the official SIGMA binary for BERT-base (latency/communication; zero weights as released).
#
# SIGMA has no separate dealer process: each party's process first runs SIGMAKeygen (the dealer
# pass, keys kept in CPU RAM, reported in dealer.txt) and then the online 2PC evaluation against
# the peer (evaluator.txt).  "dealer + 2 parties" therefore = 2 processes, one per party.
#
# One host with two GPUs:
#   bash baselines/sigma/launch_sigma.sh --party both --gpus 0,1 --seq-len 128 --threads 32 --reps 3
# Two hosts (run on each; the peer is the *other* host):
#   host A: bash baselines/sigma/launch_sigma.sh --party 0 --peer <ip of B> --gpus 0 --seq-len 128 --reps 3
#   host B: bash baselines/sigma/launch_sigma.sh --party 1 --peer <ip of A> --gpus 0 --seq-len 128 --reps 3
# Optional network shaping (needs root; same as PriX run_network.sh "lan"/"wan"):
#   --netem lan   -> tc qdisc ... delay 0.5ms rate 1gbit   (1 ms RTT)
#   --netem wan   -> tc qdisc ... delay 20ms  rate 100mbit
# Results: baselines/runs/sigma/<model>_s<seq>/rep<r>/P<p>/{dealer,evaluator,logs}.txt, then
#          baselines/results/sigma_latency.json via parse_sigma_logs.py.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASELINES="$(cd "$HERE/.." && pwd)"
SIGMA_DIR="${SIGMA_DIR:-$BASELINES/third_party/ezpc/GPU-MPC/experiments/sigma}"

PARTY=both; PEER=127.0.0.1; GPUS=0,1; MODEL=bert-base; SEQ=128; THREADS="$(nproc 2>/dev/null || getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 1)"; REPS=1; NETEM=""; IFACE="${IFACE:-lo}"
OUT=""; DRY=0; GPUS_SET=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --party) PARTY="$2"; shift 2;;
    --peer) PEER="$2"; shift 2;;
    --gpus) GPUS="$2"; GPUS_SET=1; shift 2;;
    --single-gpu) GPUS="0,0"; GPUS_SET=1; shift;;
    --model) MODEL="$2"; shift 2;;
    --seq-len) SEQ="$2"; shift 2;;
    --threads) THREADS="$2"; shift 2;;
    --reps) REPS="$2"; shift 2;;
    --netem) NETEM="$2"; shift 2;;
    --iface) IFACE="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --dry-run) DRY=1; shift;;
    -h|--help) sed -n 2,20p "$0"; exit 0;;
    *) echo "unknown arg $1" >&2; exit 2;;
  esac
done
(( (SEQ & (SEQ - 1)) == 0 )) || { echo "SIGMA supports power-of-two seq lengths only" >&2; exit 2; }
if [[ $DRY == 0 && $GPUS_SET == 0 && "$GPUS" == "0,1" ]] && command -v nvidia-smi >/dev/null 2>&1; then
  N_GPUS="$(nvidia-smi -L 2>/dev/null | wc -l || echo 0)"
  if [[ "$N_GPUS" == "1" ]]; then
    echo "[sigma] 1 GPU detected; falling back to --single-gpu (0,0)" >&2
    GPUS="0,0"
  fi
fi
OUT="${OUT:-$BASELINES/runs/sigma/${MODEL}_s${SEQ}}"
IFS=, read -r -a GPU_ARR <<< "$GPUS"
run() { echo "+ $*"; [[ $DRY == 1 ]] || eval "$@"; }

if [[ $DRY == 0 && ! -x "$SIGMA_DIR/sigma" ]]; then
  echo "SIGMA binary not found at $SIGMA_DIR/sigma; run baselines/sigma/setup_cuda.sh first" >&2; exit 1
fi

if [[ -n "$NETEM" ]]; then
  case "$NETEM" in
    lan) run "sudo tc qdisc replace dev $IFACE root netem delay 0.5ms rate 1gbit";;
    wan) run "sudo tc qdisc replace dev $IFACE root netem delay 20ms rate 100mbit";;
    *) echo "--netem lan|wan" >&2; exit 2;;
  esac
  trap 'sudo tc qdisc del dev '"$IFACE"' root 2>/dev/null || true' EXIT
fi

one_party() {  # party gpu peer rep
  local p="$1" gpu="$2" peer="$3" r="$4"
  local res="$SIGMA_DIR/output/P$p/models/$MODEL-$SEQ"
  local dst="$OUT/rep$r/P$p"
  run "mkdir -p '$dst'"
  run "cd '$SIGMA_DIR' && CUDA_VISIBLE_DEVICES=$gpu ./sigma $MODEL $SEQ $p $peer $THREADS > '$dst/logs.txt' 2>&1"
  run "cp '$res/dealer.txt' '$res/evaluator.txt' '$dst/'"
}

for ((r = 0; r < REPS; r++)); do
  echo "[sigma] rep $r"
  if [[ "$PARTY" == both ]]; then
    one_party 0 "${GPU_ARR[0]}" 127.0.0.1 "$r" &
    pid0=$!
    sleep 2
    one_party 1 "${GPU_ARR[1]:-${GPU_ARR[0]}}" 127.0.0.1 "$r"
    wait "$pid0"
  else
    one_party "$PARTY" "${GPU_ARR[0]}" "$PEER" "$r"
  fi
done

PY="${PYTHON:-python3}"
run "$PY '$HERE/parse_sigma_logs.py' --run-dir '$OUT' --model '$MODEL' --seq-len $SEQ --netem '${NETEM:-none}' \
  --gpu \"\$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)\" \
  --out '$BASELINES/results/sigma_latency.json'"
