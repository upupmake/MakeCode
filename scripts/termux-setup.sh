#!/usr/bin/env bash
# Install MakeCode source-run dependencies in Termux (Android aarch64).
# Tree-sitter is intentionally not installed; syntax validation stays disabled.

set -euo pipefail

if [[ "${PREFIX:-}" != *com.termux* ]]; then
    echo "This script must run inside Termux (PREFIX=$PREFIX)." >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# jiter and other Rust extensions use maturin; without this, the build fails
# with "Failed to determine Android API level".
export ANDROID_API_LEVEL="${ANDROID_API_LEVEL:-24}"

pkg update -y
pkg install -y python rust clang make pkg-config libffi libyaml openssl git

# Install everything except tiktoken first. tiktoken is optional at runtime and
# may fail to build on some Termux/Python combinations.
REQ_TMP="$HOME/.makecode-termux-requirements.txt"
trap 'rm -f "$REQ_TMP"' EXIT
grep -v '^tiktoken' requirements.txt > "$REQ_TMP"

python -m pip install \
    --extra-index-url https://termux-user-repository.github.io/pypi/ \
    -r "$REQ_TMP"

if ! python -m pip install \
    --extra-index-url https://termux-user-repository.github.io/pypi/ \
    tiktoken; then
    echo "[warn] tiktoken install failed; token counting will use estimation mode." >&2
fi

echo
echo "Termux dependencies are ready."
echo "Start MakeCode with:"
echo "  cd \"$REPO_ROOT\" && python main.py --simple"
echo "Tree-sitter was not installed; syntax validation will be skipped."
