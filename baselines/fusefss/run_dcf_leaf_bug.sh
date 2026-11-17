#!/usr/bin/env bash
# Reproduces the FuseFSS dcf.hpp:149 cutpoint leaf-sign bug (see fusefss/README.md).
#
#   bash baselines/fusefss/run_dcf_leaf_bug.sh [--trials N] [--seed S] [--out PATH]
#
# Clones the pinned artifact into baselines/third_party/FuseFSS, builds
# dcf_leaf_bug.cpp against the artifact's header with g++ (no CUDA or CMake),
# and writes baselines/results/fusefss_dcf_leaf_bug.json. Exits non-zero unless
# off-cutpoint checks pass cleanly, cutpoint corruption occurs at every width,
# and leaf sign negation fixes every corrupt key.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

FUSEFSS_URL="https://github.com/ponyyuhan/FuseFSS.git"
FUSEFSS_COMMIT="6f8dbbe87f5cb434985ed3b8ded30dc637de1cd2"
SRC="$TP/FuseFSS"
BIN="$TP/build/fusefss_dcf_leaf_bug"
OUT="$BASELINES_DIR/results/fusefss_dcf_leaf_bug.json"

PASS_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT="$2"
      shift 2
      ;;
    *)
      PASS_ARGS+=("$1")
      shift
      ;;
  esac
done

clone_pinned "$FUSEFSS_URL" "$SRC" "$FUSEFSS_COMMIT"
mkdir -p "$(dirname "$BIN")" "$(dirname "$OUT")"
g++ -std=c++17 -O2 -I"$SRC/include" \
  "$BASELINES_DIR/fusefss/dcf_leaf_bug.cpp" \
  -o "$BIN"

status=0
json="$("$BIN" "${PASS_ARGS[@]}")" || status=$?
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
