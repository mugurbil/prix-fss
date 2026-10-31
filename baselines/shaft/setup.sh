#!/usr/bin/env bash
# Set up the official SHAFT artifact (andeskyl/SHAFT, NDSS'25) for CPU runs.
#
#   bash baselines/shaft/setup.sh
#
# Creates (all untracked):
#   baselines/third_party/shaft            pinned clone of andeskyl/SHAFT
#   baselines/third_party/venvs/shaft      Python 3.10 venv: torch 2.0.1+cpu, SHAFT (crypten fork),
#                                          transformers 4.45.0 (the version SHAFT's README pins)
# Upstream README pins torch==2.0.1 (cu118 wheels) and transformers v4.45.0 on Python 3.10.12; we
# use the CPU wheel of the same torch version because the PriX evaluation host has no GPU.
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

SHAFT_COMMIT="${SHAFT_COMMIT:-e7536c94d256a7437f543c0a47fa2208247c91e2}"
VENV="$TP/venvs/shaft"

ensure_uv
clone_pinned https://github.com/andeskyl/SHAFT.git "$TP/shaft" "$SHAFT_COMMIT"

"$UV" python install 3.10
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" venv --python 3.10 "$VENV"
fi
PIP=("$UV" pip install --python "$VENV/bin/python")

"${PIP[@]}" --index-url https://download.pytorch.org/whl/cpu \
  torch==2.0.1 torchvision==0.15.2
"${PIP[@]}" wheel==0.40.0 setuptools
# SHAFT itself (crypten fork).  requirements.txt: numpy<2, omegaconf, onnx, pandas, pyyaml, scipy, ...
# onnx is pinned to a release contemporary with torch 2.0.1 so that crypten.nn.from_pytorch works.
"${PIP[@]}" "numpy<2" "onnx==1.14.1" "protobuf<4" "omegaconf>=2.0.6" pandas pyyaml scipy scikit-learn future
"${PIP[@]}" --no-deps --reinstall-package shaft "$TP/shaft"
"${PIP[@]}" "transformers==4.45.0" "tokenizers<0.21" "huggingface_hub<1.0" safetensors "accelerate==1.0.1"

"$VENV/bin/python" - <<'EOF'
import torch, transformers, crypten, onnx, numpy
print("torch", torch.__version__, "transformers", transformers.__version__,
      "crypten(shaft)", crypten.__version__, "onnx", onnx.__version__, "numpy", numpy.__version__)
import crypten.mpc.provider.ttp_provider as t
assert hasattr(t.TTPServer, "generate_trig_triple"), "not the SHAFT fork of CrypTen"
EOF
echo "[baselines] SHAFT ready: $VENV/bin/python baselines/shaft/run_shaft_glue.py --help"
