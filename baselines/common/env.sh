# Shared shell helpers for the baseline setup scripts.  Source, don't execute.
#
#   BASELINES_DIR   absolute path of baselines/
#   TP              baselines/third_party (untracked; see baselines/.gitignore)
#   UV              path of a uv binary (downloaded on demand into $TP/tools)
set -euo pipefail

BASELINES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_ROOT="$(cd "$BASELINES_DIR/.." && pwd)"
TP="$BASELINES_DIR/third_party"
mkdir -p "$TP/tools" "$TP/venvs"

UV_VERSION="${UV_VERSION:-0.9.5}"
export UV_PYTHON_INSTALL_DIR="$TP/python"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$TP/uv-cache}"

ensure_uv() {
  if command -v uv >/dev/null 2>&1 && [[ -z "${BASELINES_FORCE_LOCAL_UV:-}" ]]; then
    UV="$(command -v uv)"
  else
    UV="$TP/tools/uv"
    if [[ ! -x "$UV" ]]; then
      echo "[baselines] downloading uv $UV_VERSION into $TP/tools" >&2
      curl -LsSf "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/uv-x86_64-unknown-linux-gnu.tar.gz" \
        | tar xz -C "$TP/tools" --strip-components=1
    fi
  fi
  export UV
}

# clone_pinned <url> <dir> <commit> [sparse paths...]
clone_pinned() {
  local url="$1" dir="$2" commit="$3"; shift 3
  if [[ ! -d "$dir/.git" ]]; then
    GIT_TERMINAL_PROMPT=0 git clone --filter=blob:none --no-checkout "$url" "$dir"
  fi
  if [[ $# -gt 0 ]]; then
    git -C "$dir" sparse-checkout set "$@"
  fi
  GIT_TERMINAL_PROMPT=0 git -C "$dir" fetch -q origin "$commit" 2>/dev/null || true
  git -C "$dir" -c advice.detachedHead=false checkout -q "$commit"
  echo "[baselines] $dir @ $(git -C "$dir" rev-parse HEAD)" >&2
}

# Pinned commits of the PyTorch artifacts, shared by the setup scripts and the benchmark drivers.
CURL_COMMIT="${CURL_COMMIT:-b1147490af77706c83c810604cac3c059d2ae457}"
SHAFT_COMMIT="${SHAFT_COMMIT:-e7536c94d256a7437f543c0a47fa2208247c91e2}"

# Clones only (no venvs): benchmark_prix_vs_crypten.py imports both from the clones.
clone_pytorch_baselines() {
  clone_pinned https://github.com/jimouris/curl.git "$TP/curl" "$CURL_COMMIT"
  clone_pinned https://github.com/andeskyl/SHAFT.git "$TP/shaft" "$SHAFT_COMMIT"
}
