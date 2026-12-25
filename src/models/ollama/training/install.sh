#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
LLAMA_DIR=${LLAMA_DIR:-$SCRIPT_DIR/llama}

require_command() {
    if ! command -v "$1" >/dev/null 2>&1; then
        echo "[llama.cpp] ERROR: '$1' is required but is not installed." >&2
        exit 1
    fi
}

require_command git
require_command cmake

if [ -e "$LLAMA_DIR" ] && [ ! -d "$LLAMA_DIR/.git" ]; then
    echo "[llama.cpp] ERROR: install path exists but is not a Git checkout: $LLAMA_DIR" >&2
    exit 1
fi

if [ ! -d "$LLAMA_DIR/.git" ]; then
    printf '%s\n' "[llama.cpp] Cloning into $LLAMA_DIR"
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
else
    printf '%s\n' "[llama.cpp] Updating existing checkout at $LLAMA_DIR"
    git -C "$LLAMA_DIR" pull --ff-only
fi

printf '%s\n' "[llama.cpp] Configuring quantizer build"
if [ "$(uname -s)" = "Darwin" ]; then
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
        -DGGML_METAL=ON \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF
else
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build" \
        -DLLAMA_BUILD_TOOLS=ON \
        -DLLAMA_BUILD_EXAMPLES=OFF \
        -DLLAMA_BUILD_TESTS=OFF
fi

printf '%s\n' "[llama.cpp] Building llama-quantize"
cmake --build "$LLAMA_DIR/build" --config Release \
    --target llama-quantize --parallel

if [ ! -x "$LLAMA_DIR/build/bin/llama-quantize" ]; then
    echo "[llama.cpp] ERROR: build completed without an executable quantizer." >&2
    exit 1
fi

printf '%s\n' "[llama.cpp] Installed converter: $LLAMA_DIR/convert_hf_to_gguf.py"
printf '%s\n' "[llama.cpp] Installed quantizer: $LLAMA_DIR/build/bin/llama-quantize"
