#!/bin/sh
set -eu

# Creates/updates this backend's own venv (training/pytorch/.venv) and prints
# its python path on the last line. Re-installs only when requirements.txt
# changes. PYTORCH_PYTHON picks the interpreter (default: newest python3.x
# >= 3.10 on PATH).

BACKEND_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
VENV_DIR="$BACKEND_DIR/.venv"
REQUIREMENTS="$BACKEND_DIR/requirements.txt"
STAMP="$VENV_DIR/.requirements.sha256"

find_python() {
    if [ -n "${PYTORCH_PYTHON:-}" ]; then
        echo "$PYTORCH_PYTHON"
        return 0
    fi
    for minor in 14 13 12 11 10; do
        if command -v "python3.$minor" >/dev/null 2>&1; then
            command -v "python3.$minor"
            return 0
        fi
    done
    return 1
}

if [ ! -x "$VENV_DIR/bin/python" ]; then
    if ! PY=$(find_python); then
        echo "[train] ERROR: the PyTorch backend needs Python >= 3.10 (set PYTORCH_PYTHON)" >&2
        exit 1
    fi
    echo "[train] Creating PyTorch backend venv with $PY" >&2
    "$PY" -m venv "$VENV_DIR"
fi

WANT=$(shasum -a 256 "$REQUIREMENTS" | cut -d' ' -f1)
if [ "$(cat "$STAMP" 2>/dev/null || true)" != "$WANT" ]; then
    echo "[train] Installing PyTorch backend dependencies" >&2
    "$VENV_DIR/bin/python" -m pip install --quiet --upgrade pip >&2
    "$VENV_DIR/bin/python" -m pip install --quiet -r "$REQUIREMENTS" >&2
    echo "$WANT" > "$STAMP"
fi

echo "$VENV_DIR/bin/python"
