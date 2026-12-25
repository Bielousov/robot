#!/usr/bin/env python3
"""Merge a PyTorch backend LoRA adapter into its base model.

Writes a plain Hugging Face model directory (safetensors, config, tokenizer,
chat template, plus the model's own remote code files when it has them) -
the same layout the darwin/aarch64 backends produce for `ollama create`.

Usage: merge_adapter.py <base_model> <adapter_dir> <output_dir>
"""
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <base_model> <adapter_dir> <output_dir>")
        sys.exit(1)

    base_model_name, adapter_dir, output_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    hf_token = os.environ.get("TRAINING_HF_TOKEN") or None

    print(f"[train] Loading base model {base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True, token=hf_token)
    # Merged on CPU in the base model's own precision: merging is a one-off
    # matrix add per layer, and CPU avoids holding a second copy on the GPU.
    model = AutoModelForCausalLM.from_pretrained(
        base_model_name, trust_remote_code=True, dtype=torch.bfloat16, token=hf_token
    )

    print(f"[train] Loading adapter from {adapter_dir}...")
    model = PeftModel.from_pretrained(model, adapter_dir)

    print("[train] Merging adapter...")
    model = model.merge_and_unload()

    print(f"[train] Saving merged model to {output_dir}...")
    model.save_pretrained(output_dir, safe_serialization=True)
    tokenizer.save_pretrained(output_dir)
    print(f"[train] Merged model saved to {output_dir}")


if __name__ == "__main__":
    main()
