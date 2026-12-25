#!/usr/bin/env python3
"""Exit 0 if MLX (mlx_lm) can't load <base_model>, so train.sh should use
this PyTorch backend instead; exit 1 if MLX supports it; exit 3 if it
couldn't tell (e.g. config.json unreachable). Prints the model_type.

Resolves the architecture exactly the way mlx_lm itself does when loading
(mlx_lm.utils._get_classes): config.json's model_type, through
MODEL_REMAPPING, to an importable mlx_lm.models.<type> module. Only
config.json is fetched, not the weights.

Runs in the main venv (the one with mlx_lm), not this backend's own.
"""
import importlib
import json
import os
import sys
from pathlib import Path


def model_type(base_model: str) -> str:
    local = Path(base_model) / "config.json"
    if local.is_file():
        path = local
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            base_model, "config.json", token=os.environ.get("TRAINING_HF_TOKEN") or None
        )
    with open(path) as f:
        return json.load(f)["model_type"]


def mlx_supports(model_type_name: str) -> bool:
    try:
        from mlx_lm.utils import MODEL_REMAPPING
    except ImportError:
        MODEL_REMAPPING = {}
    name = MODEL_REMAPPING.get(model_type_name, model_type_name)
    try:
        importlib.import_module(f"mlx_lm.models.{name}")
        return True
    except ImportError:
        return False


def main():
    if len(sys.argv) != 2:
        print(f"Usage: {sys.argv[0]} <base_model>", file=sys.stderr)
        sys.exit(2)
    try:
        name = model_type(sys.argv[1])
    except Exception as exc:
        print(f"could not read config.json: {exc}", file=sys.stderr)
        sys.exit(3)
    supported = mlx_supports(name)
    print(name)
    sys.exit(1 if supported else 0)


if __name__ == "__main__":
    main()
