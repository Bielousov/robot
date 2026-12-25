#!/usr/bin/env python3
"""Verify an Ollama store's model architecture matches the fused source model."""
import json
import os
import sys
from pathlib import Path


def manifest_path_for(store_dir, model_name):
    candidates = (
        os.path.join(
            store_dir,
            "manifests-v2",
            "ollama.com",
            "library",
            model_name,
            "latest",
        ),
        os.path.join(
            store_dir,
            "manifests",
            "registry.ollama.ai",
            "library",
            model_name,
            "latest",
        ),
    )
    return next((path for path in candidates if os.path.isfile(path)), None)


def read_blob(store_dir, descriptor, description):
    digest = descriptor.get("digest", "")
    if not digest.startswith("sha256:"):
        raise SystemExit(
            f"[train] ERROR: invalid digest for Ollama {description}: {digest}"
        )

    blob_path = os.path.join(store_dir, "blobs", digest.replace(":", "-", 1))
    if (
        not os.path.isfile(blob_path)
        or os.path.getsize(blob_path) != descriptor.get("size")
    ):
        raise SystemExit(
            f"[train] ERROR: Ollama {description} blob is missing or has an "
            f"unexpected size: {blob_path}"
        )
    return blob_path


def verify_dimensions(actual_dimensions, architecture, expected_dimensions):
    for key, expected in expected_dimensions.items():
        actual = actual_dimensions.get(key)
        if expected is not None and actual != expected:
            raise SystemExit(
                f"[train] ERROR: Ollama store does not match fused model: "
                f"{architecture}.{key} is {actual}, expected {expected}. "
                "Do not upload this store; rerun model creation."
            )


def read_gguf_dimensions(blob_path, expected_dimensions):
    gguf_python = Path(__file__).resolve().parent / "llama" / "gguf-py"
    if not gguf_python.is_dir():
        raise SystemExit(
            f"[train] ERROR: GGUF metadata reader is missing: {gguf_python}. "
            "Run src/models/ollama/training/install.sh first."
        )

    sys.path.insert(0, str(gguf_python))
    try:
        import gguf
    except ImportError as error:
        raise SystemExit(
            f"[train] ERROR: cannot load llama.cpp's GGUF metadata reader: {error}"
        ) from error

    reader = gguf.GGUFReader(blob_path)
    architecture_field = reader.fields.get("general.architecture")
    if architecture_field is None:
        raise SystemExit("[train] ERROR: GGUF model has no general.architecture metadata")
    architecture = architecture_field.contents()
    actual_dimensions = {}
    for key in expected_dimensions:
        field = reader.fields.get(f"{architecture}.{key}")
        if field is not None:
            actual_dimensions[key] = field.contents()
    verify_dimensions(actual_dimensions, architecture, expected_dimensions)
    return architecture


def main():
    if len(sys.argv) != 4:
        raise SystemExit(
            f"Usage: {sys.argv[0]} <model_name> <store_dir> <fused_config.json>"
        )

    model_name, store_dir, config_path = sys.argv[1:]
    manifest_path = manifest_path_for(store_dir, model_name)
    if manifest_path is None:
        raise SystemExit(
            f"[train] ERROR: Ollama did not create a model manifest in "
            f"{store_dir}/manifests-v2/ollama.com/library/{model_name}/latest "
            f"or {store_dir}/manifests/registry.ollama.ai/library/"
            f"{model_name}/latest"
        )

    with open(manifest_path, encoding="utf-8") as file:
        manifest = json.load(file)
    config_blob_path = read_blob(store_dir, manifest["config"], "config")
    with open(config_blob_path, encoding="utf-8") as file:
        model_info = json.load(file)
    model_format = model_info.get("model_format")
    if model_format != "gguf":
        raise SystemExit(
            f"[train] ERROR: Ollama model format is {model_format!r}, not GGUF. "
            "This store may require MLX and cannot be used by the RPi CPU runtime."
        )

    layers = manifest.get("layers", [])
    for layer in layers:
        read_blob(store_dir, layer, layer.get("name", "layer"))

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    expected_dimensions = {
        "block_count": config.get("num_hidden_layers"),
        "embedding_length": config.get("hidden_size"),
    }

    model_layer = next(
        (
            layer
            for layer in layers
            if layer.get("mediaType") == "application/vnd.ollama.image.model"
        ),
        None,
    )
    if model_layer is not None:
        blob_path = read_blob(store_dir, model_layer, "model")
        metadata_path = os.path.join(
            store_dir,
            "metadata",
            f"{model_layer['digest'].replace(':', '-', 1)}.json",
        )
        if not os.path.isfile(metadata_path):
            architecture = read_gguf_dimensions(blob_path, expected_dimensions)
        else:
            with open(metadata_path, encoding="utf-8") as file:
                metadata = json.load(file)["kv"]
            architecture = metadata.get("general.architecture")
            actual_dimensions = {
                key: metadata.get(f"{architecture}.{key}")
                for key in expected_dimensions
            }
            verify_dimensions(actual_dimensions, architecture, expected_dimensions)
        model_size = os.path.getsize(blob_path)
    else:
        raise SystemExit(
            "[train] ERROR: GGUF Ollama manifest has no model layer"
        )

    blob_size_gib = model_size / (1024**3)
    print(
        f"[train] Verified Ollama model: {architecture}, "
        f"{expected_dimensions['block_count']} layers, "
        f"{expected_dimensions['embedding_length']} hidden size, "
        f"{blob_size_gib:.2f} GiB GGUF model"
    )


if __name__ == "__main__":
    main()
