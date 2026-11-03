#!/usr/bin/env bash
# Set up the official Curl artifact (jimouris/curl, CAMLIS'24), which also holds Fission's code.
#
#   bash baselines/curl/setup.sh
#
# Creates (all untracked):
#   baselines/third_party/curl             pinned clone of jimouris/curl (never edited)
#   baselines/third_party/venvs/curl       Python 3.11 venv with dependencies from Curl's release window
#
# Upstream only gives lower bounds (requirements.txt: jax>=0.5.1, transformers<5, pywavelets<1.6), and
# newer releases no longer import it unmodified.  The pins below are releases from around the
# pinned commit (2025-04), which is how we avoid patching upstream.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

CURL_COMMIT="${CURL_COMMIT:-b1147490af77706c83c810604cac3c059d2ae457}"
VENV="$TP/venvs/curl"

ensure_uv
clone_pinned https://github.com/jimouris/curl.git "$TP/curl" "$CURL_COMMIT"

"$UV" python install 3.11
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" venv --python 3.11 "$VENV"
fi
PIP=("$UV" pip install --python "$VENV/bin/python")

"${PIP[@]}" --index-url https://download.pytorch.org/whl/cpu torch==2.6.0
"${PIP[@]}" "numpy<2" "jax[cpu]==0.5.1" "pywavelets==1.5.0" "transformers==4.50.0" "tiktoken==0.9.0" \
  "omegaconf==2.3.0" "onnx==1.17.0" "pandas<3" pyyaml "scipy<1.16" "scikit-learn<1.7" future tensorboard

# Curl is imported from the clone through PYTHONPATH, not installed: its examples/llms/models live
# outside the package, and running from the clone keeps the tested code exactly the pinned tree.
cd "$TP/curl"
PYTHONPATH="$TP/curl" "$VENV/bin/python" - <<'EOF'
import curl, jax, numpy, pywt, torch, transformers
print("curl", curl.__version__, "torch", torch.__version__, "jax", jax.__version__, "numpy", numpy.__version__,
      "pywt", pywt.__version__, "transformers", transformers.__version__)
EOF
if [[ -n "$(git -C "$TP/curl" status --porcelain)" ]]; then
  echo "[baselines] ERROR: the Curl clone is dirty" >&2
  exit 1
fi
echo "[baselines] Curl ready: $VENV/bin/python baselines/curl/run_curl.py --help"
