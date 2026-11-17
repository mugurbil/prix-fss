#!/usr/bin/env bash
# Reproduces the FuseFSS mask leak (see baselines/fusefss/README.md).
#
#   bash baselines/fusefss/run_mask_leak.sh [--trials N] [--seed S]
#
# Clones the pinned artifact into baselines/third_party/FuseFSS, builds the
# CPU-only harness with g++ (no CUDA or CMake needed) and writes
# baselines/results/fusefss_mask_leak.json. Exits non-zero unless r is
# recovered in every DCF-path trial.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

FUSEFSS_URL="https://github.com/ponyyuhan/FuseFSS.git"
FUSEFSS_COMMIT="6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2"
SRC="$TP/FuseFSS"
BIN="$TP/build/fusefss_mask_leak"
OUT="$BASELINES_DIR/results/fusefss_mask_leak.json"

clone_pinned "$FUSEFSS_URL" "$SRC" "$FUSEFSS_COMMIT"
mkdir -p "$(dirname "$BIN")" "$(dirname "$OUT")"
g++ -std=c++17 -O2 -I"$SRC/include" \
  "$BASELINES_DIR/fusefss/mask_leak.cpp" \
  "$SRC/src/interval_lut.cpp" "$SRC/src/dmpf.cpp" "$SRC/src/masked_compile.cpp" \
  -o "$BIN"

status=0
json="$("$BIN" "$@")" || status=$?
python3 - "$json" "$FUSEFSS_URL" "$FUSEFSS_COMMIT" "$(g++ --version | head -1)" > "$OUT" <<'EOF'
import datetime
import json
import sys

res = json.loads(sys.argv[1])
res["artifact"] = {"url": sys.argv[2], "commit": sys.argv[3]}
res["compiler"] = sys.argv[4]
res["date"] = datetime.date.today().isoformat()
print(json.dumps(res, indent=2))
EOF
cat "$OUT"
exit $status
