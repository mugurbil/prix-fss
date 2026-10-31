#!/usr/bin/env bash
# Set up SecretFlow SPU (PUMA's runtime) for CPU runs.
#
#   bash baselines/spu/setup.sh
#
# Creates (all untracked):
#   baselines/third_party/venvs/spu          Python 3.11 venv: spu==0.9.5 wheel (PyPI, manylinux x86_64),
#                                            jax[cpu]==0.4.34 (newest jax the wheel allows), flax,
#                                            transformers 4.45.0 (Flax BERT), torch-cpu (to load the
#                                            textattack pytorch_model.bin into Flax).
#   baselines/third_party/spu                source of the matching SPU release tag (reference only)
#   baselines/third_party/puma_benchmarks    AntCPLab/puma_benchmarks (official PUMA artifact)
source "$(dirname "${BASH_SOURCE[0]}")/../common/env.sh"

SPU_VERSION="${SPU_VERSION:-0.9.5}"
SPU_TAG="${SPU_TAG:-0.9.5rc2}"  # no final 0.9.5 tag upstream; rc2 is the closest source of the 0.9.5 wheel
PUMA_BENCH_COMMIT="${PUMA_BENCH_COMMIT:-df36d1ec5b51e6ee47f8959cef629d0ad7010ea8}"
VENV="$TP/venvs/spu"

ensure_uv
if [[ ! -d "$TP/spu/.git" ]] || [[ "$(git -C "$TP/spu" describe --tags --exact-match 2>/dev/null)" != "$SPU_TAG" ]]; then
  rm -rf "$TP/spu"
  GIT_TERMINAL_PROMPT=0 git clone -q --depth 1 --branch "$SPU_TAG" https://github.com/secretflow/spu.git "$TP/spu"
fi
echo "[baselines] spu source @ $(git -C "$TP/spu" rev-parse HEAD) ($SPU_TAG)" >&2
clone_pinned https://github.com/AntCPLab/puma_benchmarks.git "$TP/puma_benchmarks" "$PUMA_BENCH_COMMIT"

"$UV" python install 3.11
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" venv --python 3.11 "$VENV"
fi
PIP=("$UV" pip install --python "$VENV/bin/python")
"${PIP[@]}" "spu==${SPU_VERSION}" "jax[cpu]==0.4.34" "jaxlib==0.4.34" "flax==0.10.0" "optax<0.2.4" "numpy<2" \
  "transformers==4.45.0" "tokenizers<0.21" "huggingface_hub<1.0" safetensors
"${PIP[@]}" --index-url https://download.pytorch.org/whl/cpu "torch==2.4.1"

"$VENV/bin/python" - <<'EOF'
import jax, flax, spu, transformers, torch
import spu.utils.simulation as spsim
import spu.libspu as libspu
print("spu", spu.__version__, "jax", jax.__version__, "flax", flax.__version__,
      "transformers", transformers.__version__, "torch", torch.__version__)
from transformers import FlaxBertForSequenceClassification  # noqa: F401
EOF
echo "[baselines] SPU ready: $VENV/bin/python baselines/spu/run_puma_glue.py --help"
