"""Single-device, completion-only LoRA and QLoRA training."""

import json
import math
import random
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from .models import load_local


def records(path, tokenizer, max_length):
    """Yield prompt-masked examples. Never silently truncate a target."""
    with Path(path).open(encoding="utf-8-sig") as data:
        for line_no, line in enumerate(data, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                prompt, completion = row["prompt"], row["completion"]
                if not all(isinstance(s, str) and s.strip() for s in (prompt, completion)):
                    raise ValueError
            except (ValueError, KeyError, TypeError) as error:
                raise ValueError(f"{path}:{line_no} needs prompt and completion strings") from error
            prefix = tokenizer.encode(prompt, add_special_tokens=True)
            target = tokenizer.encode(completion, add_special_tokens=False)
            if not prefix or not target:
                raise ValueError(f"{path}:{line_no} tokenized to an empty prompt or target")
            if tokenizer.eos_token_id is not None and target[-1] != tokenizer.eos_token_id:
                target.append(tokenizer.eos_token_id)
            if len(prefix) + len(target) > max_length:
                raise ValueError(f"{path}:{line_no} exceeds the {max_length}-token limit")
            yield prefix + target, [-100] * len(prefix) + target


def train(
    path,
    data,
    output,
    *,
    device="auto",
    weights="auto",
    epochs=1,
    rank=8,
    lr=0.0002,
    accumulate=4,
    max_length=512,
    seed=42,
    checkpoint=True,
):
    if min(epochs, rank, accumulate, max_length) < 1 or lr <= 0 or not math.isfinite(lr):
        raise ValueError("Training settings must be positive and finite")
    dest = Path(output)
    if dest.exists():
        raise ValueError(f"Choose a new adapter directory. {dest} already exists")
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model, tokenizer = load_local(path, device=device, weights=weights)
    max_length = min(max_length, model.config.max_position_embeddings)
    examples = list(records(data, tokenizer, max_length))
    if not examples:
        raise ValueError("The training file has no examples")

    model.config.use_cache = False
    if weights in {"nf4", "int8"}:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    if checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    config = LoraConfig(
        task_type="CAUSAL_LM",
        r=rank,
        lora_alpha=2 * rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    model = get_peft_model(model, config)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0)
    location = model.get_input_embeddings().weight.device
    amp_dtype = (
        torch.bfloat16
        if location.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    amp = location.type == "cuda" and weights != "fp32"
    scaler = torch.amp.GradScaler("cuda", enabled=amp and amp_dtype == torch.float16)
    steps, losses = 0, []
    for _ in range(epochs):
        rng.shuffle(examples)
        total = 0.0
        count = 0
        for start in range(0, len(examples), accumulate):
            batch = examples[start : start + accumulate]
            sizes = [sum(y != -100 for y in labels) for _, labels in batch]
            optimizer.zero_grad(set_to_none=True)
            for (ids, labels), size in zip(batch, sizes):
                inputs = torch.tensor([ids], device=location)
                targets = torch.tensor([labels], device=location)
                with torch.autocast(device_type=location.type, dtype=amp_dtype, enabled=amp):
                    loss = model(input_ids=inputs, labels=targets, use_cache=False).loss
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite training loss. Try a smaller learning rate")
                scaler.scale(loss * (size / sum(sizes))).backward()
                total += loss.item() * size
                count += size
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            steps += 1
        losses.append(total / count)
    info = {
        "examples": len(examples),
        "steps": steps,
        "epoch_loss": losses,
        "trainable_parameters": sum(p.numel() for p in params),
        "weights": weights,
        "rank": rank,
        "learning_rate": lr,
        "seed": seed,
    }
    dest.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(dest, safe_serialization=True, save_embedding_layers=False)
    (dest / "training.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
