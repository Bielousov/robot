#!/bin/sh
set -eu

# Registers an already-trained/uploaded Ollama model store (build/$MODEL_NAME/,
# produced by train.sh's isolated `ollama create` and rsynced over) into this
# machine's actual Ollama models directory. Run this on the target machine
# (e.g. the RPi5) after uploading.
#
# This does NOT run `ollama create` - the model was already converted into
# Ollama's content-addressed blob storage on the training machine, so there's
# nothing left to build here, just files to put in the right place. That
# means this script needs no running Ollama server and no `ollama` binary at
# all - it's a plain file copy/merge.

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
PROJECT_ROOT=$(CDPATH= cd -- "$SCRIPT_DIR/../../.." && pwd)

# Load .env if it exists
if [ -f "$PROJECT_ROOT/.env" ]; then
    set -a
    . "$PROJECT_ROOT/.env"
    set +a
fi

MODEL_NAME=${1:-${OLLAMA_MODEL_NAME:-pip}}

BUILD_DIR=${BUILD_DIR:-$SCRIPT_DIR/build/$MODEL_NAME}
SOURCE_STORE="$BUILD_DIR"

# Matches lib/ollama/client.py's MODELS_PATH (OllamaClient sets OLLAMA_MODELS
# to this same directory before spawning its own `ollama serve`), so once
# the blobs/manifest are copied here, the robot's next `ollama serve` start
# finds the model with no further registration step.
TARGET_STORE=${OLLAMA_MODELS:-$PROJECT_ROOT/src/lib/ollama/models}

require_file() {
    if [ ! -e "$1" ]; then
        echo "[install] ERROR: missing $1" >&2
        exit 1
    fi
}

printf '%s\n' "[install] Model name: $MODEL_NAME"
printf '%s\n' "[install] Source store: $SOURCE_STORE"
printf '%s\n' "[install] Target store: $TARGET_STORE"

require_file "$SOURCE_STORE/blobs"

MANIFEST_V2="$SOURCE_STORE/manifests-v2/ollama.com/library/$MODEL_NAME/latest"
MANIFEST_V1="$SOURCE_STORE/manifests/registry.ollama.ai/library/$MODEL_NAME/latest"
if [ -f "$MANIFEST_V2" ]; then
    MANIFEST="$MANIFEST_V2"
elif [ -f "$MANIFEST_V1" ]; then
    MANIFEST="$MANIFEST_V1"
else
    echo "[install] ERROR: missing manifest for '$MODEL_NAME' in either supported Ollama store layout" >&2
    echo "[install] Did the upload finish? Re-sync $SOURCE_STORE/ and try again." >&2
    exit 1
fi

if [ -z "$(ls -A "$SOURCE_STORE/blobs" 2>/dev/null)" ]; then
    echo "[install] ERROR: Blob store is empty: $SOURCE_STORE/blobs" >&2
    echo "[install] Did the upload finish? Re-sync $SOURCE_STORE/ and try again." >&2
    exit 1
fi

if ! command -v python3 >/dev/null 2>&1; then
    echo "[install] ERROR: python3 is required to validate the uploaded Ollama store" >&2
    exit 1
fi

python3 - "$SOURCE_STORE" "$MANIFEST" <<'PYEOF'
import json
import os
import sys

store_dir, manifest_path = sys.argv[1:]
with open(manifest_path, encoding="utf-8") as file:
    manifest = json.load(file)

def check_blob(descriptor, description):
    digest = descriptor.get("digest", "")
    if not digest.startswith("sha256:"):
        raise SystemExit(f"[install] ERROR: invalid {description} blob digest: {digest}")
    path = os.path.join(store_dir, "blobs", digest.replace(":", "-", 1))
    if not os.path.isfile(path) or os.path.getsize(path) != descriptor.get("size"):
        raise SystemExit(f"[install] ERROR: missing or incomplete {description} blob: {path}")
    return path

config_path = check_blob(manifest["config"], "config")
with open(config_path, encoding="utf-8") as file:
    model_info = json.load(file)
if model_info.get("model_format") != "gguf":
    raise SystemExit(
        f"[install] ERROR: model format is {model_info.get('model_format')!r}, not GGUF. "
        "This model may require MLX and cannot run on the RPi CPU. "
        "Rebuild it with the GGUF export path in train.sh."
    )

layers = manifest.get("layers", [])
model_layer = next(
    (layer for layer in layers if layer.get("mediaType") == "application/vnd.ollama.image.model"),
    None,
)
if model_layer is None:
    raise SystemExit("[install] ERROR: GGUF manifest has no model layer")
for layer in layers:
    check_blob(layer, layer.get("name", "model"))
PYEOF

printf '%s\n' "[install] Registering model blobs..."
mkdir -p "$TARGET_STORE"
if command -v rsync >/dev/null 2>&1; then
    printf '%s\n' "[install] Using rsync; unchanged blobs will be hard-linked when source and target share a filesystem"
    rsync -a --link-dest="$SOURCE_STORE" "$SOURCE_STORE/" "$TARGET_STORE/"
else
    printf '%s\n' "[install] rsync not found; falling back to a full file copy"
    cp -R "$SOURCE_STORE/." "$TARGET_STORE/"
fi

printf '%s\n' "[install] Registered model: $MODEL_NAME"
printf '%s\n' "[install] Restart the robot service to pick it up: sudo systemctl restart robot.service"
