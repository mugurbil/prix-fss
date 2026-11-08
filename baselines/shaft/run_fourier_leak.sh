#!/usr/bin/env bash
# Reproduces the SHAFT Fourier-series mask leak (see baselines/shaft/README_fourier_leak.md).
#
#   bash baselines/shaft/run_fourier_leak.sh [--n N] [--seed S]
#
# Requires the SHAFT venv from baselines/shaft/setup.sh (the artifact installs as
# the `crypten` package).  Runs fourier_leak.py against the artifact's own
# generate_trig_triple / _fourier_series and writes
# baselines/results/shaft_fourier_leak.json.  Exits non-zero unless the TFP
# attacker recovers every Fourier argument to <= 1 ULP.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

SHAFT_URL="https://github.com/andeskyl/SHAFT.git"
SHAFT_COMMIT="e7536c94d256a7437f543c0a47fa2208247c91e2"
SRC="$TP/shaft"
PY="$TP/venvs/shaft/bin/python"
OUT="$BASELINES_DIR/results/shaft_fourier_leak.json"

if [[ ! -x "$PY" ]]; then
  echo "[baselines] SHAFT venv missing; run: bash baselines/shaft/setup.sh" >&2
  exit 2
fi
mkdir -p "$(dirname "$OUT")"

status=0
json="$("$PY" "$BASELINES_DIR/shaft/fourier_leak.py" "$@")" || status=$?

HEAD_COMMIT="$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo "$SHAFT_COMMIT")"
python3 - "$json" "$SHAFT_URL" "$HEAD_COMMIT" "$("$PY" --version 2>&1)" > "$OUT" <<'EOF'
import datetime
import json
import sys

res = json.loads(sys.argv[1])
res["artifact"] = {"url": sys.argv[2], "commit": sys.argv[3]}
res["python"] = sys.argv[4]
res["date"] = datetime.date.today().isoformat()
print(json.dumps(res, indent=2))
EOF
cat "$OUT"
exit $status
