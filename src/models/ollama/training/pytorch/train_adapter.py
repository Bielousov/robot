#!/usr/bin/env python3
"""Train a LoRA adapter with PyTorch + PEFT (Apple GPU via MPS, else CPU).

Workaround backend for base models MLX (mlx_lm) can't load, e.g.
LiquidAI/LFM3-1.7B (a custom conv/attention hybrid shipped as remote code).
train.sh picks it automatically (see needs_workaround.py); models MLX does
support, like Qwen2.5, keep using the darwin (MLX) backend unchanged.

Same CLI as the darwin/aarch64 adapters:
    train_adapter.py <base_model> <data_dir> <adapter_dir> <iters> <batch_size> <learning_rate>

Mirrors mlx_lm's LoRA defaults (rank 8, scale 20, every linear layer) so
the same TRAIN_ITERS/LEARNING_RATE from train.sh behave about the same as
they do on the MLX backend.
"""
import json
import os
import random
import sys
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MAX_LENGTH = 1024
LORA_RANK = 8
LORA_ALPHA = 160  # alpha / rank = 20, mlx_lm's default LoRA scale
LORA_DROPOUT = 0.0
LOG_EVERY = 10
EVAL_EVERY = 50
SEED = 7

# The robot runs the model with thinking disabled (Mind sends think=False),
# so train on replies without reasoning blocks. Templates that don't know
# this flag (e.g. Qwen2.5's) simply ignore it.
CHAT_TEMPLATE_KWARGS = {"enable_thinking": False}


def pick_device():
    if torch.backends.mps.is_available():
        return torch.device("mps"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def render(tokenizer, messages, add_generation_prompt):
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
        **CHAT_TEMPLATE_KWARGS,
    )


def token_count(tokenizer, text):
    return len(tokenizer(text, add_special_tokens=False)["input_ids"])


def encode(tokenizer, messages):
    """Token ids for the whole conversation, with labels only on the
    assistant replies. Everything else - user turns, and each reply's
    header/prefill the chat template adds (e.g. LFM3's
    "<|im_start|>assistant\\n<think></think>") - is masked with -100, so
    the model learns how Pip answers, not how to echo prompts.

    Works with any chat template: a reply's span is found by rendering the
    conversation up to it with add_generation_prompt (where the reply would
    start) and up to and including it (where it ends).
    """
    ids = tokenizer(render(tokenizer, messages, False), add_special_tokens=False)["input_ids"]
    labels = [-100] * len(ids)
    for i, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        start = token_count(tokenizer, render(tokenizer, messages[:i], True))
        end = token_count(tokenizer, render(tokenizer, messages[: i + 1], False))
        labels[start:end] = ids[start:end]
    return ids[:MAX_LENGTH], labels[:MAX_LENGTH]


def collate(batch, pad_id, device):
    width = max(len(ids) for ids, _ in batch)
    input_ids, labels, mask = [], [], []
    for ids, lab in batch:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    return (
        torch.tensor(input_ids, device=device),
        torch.tensor(labels, device=device),
        torch.tensor(mask, device=device),
    )


@torch.no_grad()
def evaluate(model, examples, batch_size, pad_id, device):
    model.eval()
    losses = []
    for i in range(0, len(examples), batch_size):
        ids, labels, mask = collate(examples[i : i + batch_size], pad_id, device)
        losses.append(model(input_ids=ids, attention_mask=mask, labels=labels).loss.item())
    model.train()
    return sum(losses) / max(len(losses), 1)


def main():
    if len(sys.argv) != 7:
        print(
            f"Usage: {sys.argv[0]} <base_model> <data_dir> <adapter_dir> "
            "<train_iters> <batch_size> <learning_rate>"
        )
        sys.exit(1)

    model_name, data_dir, adapter_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    train_iters, batch_size = int(sys.argv[4]), int(sys.argv[5])
    learning_rate = float(sys.argv[6])

    random.seed(SEED)
    torch.manual_seed(SEED)
    device, dtype = pick_device()
    hf_token = os.environ.get("TRAINING_HF_TOKEN") or None

    print(f"[train] Using PyTorch + PEFT on {device.type} ({dtype})")
    print(f"[train] Base model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=hf_token)
    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, dtype=dtype, token=hf_token
    ).to(device)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_RANK,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            target_modules="all-linear",
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )
    model.print_trainable_parameters()

    train = [encode(tokenizer, row["messages"]) for row in load_jsonl(f"{data_dir}/train.jsonl")]
    valid = [encode(tokenizer, row["messages"]) for row in load_jsonl(f"{data_dir}/valid.jsonl")]
    print(f"[train] Datasets: train={len(train)}, valid={len(valid)}")

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=learning_rate
    )

    print(f"[train] Initial validation loss: {evaluate(model, valid, batch_size, pad_id, device):.4f}")
    print(f"[train] Training for {train_iters} iterations...")
    model.train()
    order, cursor, running, started = [], 0, 0.0, time.perf_counter()
    for step in range(1, train_iters + 1):
        batch = []
        while len(batch) < batch_size:
            if cursor >= len(order):
                order, cursor = random.sample(range(len(train)), len(train)), 0
            batch.append(train[order[cursor]])
            cursor += 1

        ids, labels, mask = collate(batch, pad_id, device)
        loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        optimizer.zero_grad()
        running += loss.item()

        if step % LOG_EVERY == 0:
            rate = step / (time.perf_counter() - started)
            print(f"[train] Iter {step}: train loss {running / LOG_EVERY:.4f}, {rate:.2f} it/s")
            running = 0.0
        if step % EVAL_EVERY == 0 or step == train_iters:
            print(f"[train] Iter {step}: validation loss {evaluate(model, valid, batch_size, pad_id, device):.4f}")

    model.save_pretrained(adapter_dir)
    print(f"[train] Adapter saved to {adapter_dir}")


if __name__ == "__main__":
    main()
