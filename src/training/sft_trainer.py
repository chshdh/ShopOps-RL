import math
import random
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import get_cosine_schedule_with_warmup

from src.agent.rollout import Trajectory, encode
from src.env.oracle import solve
from src.env.task_generator import load_tasks
from src.training.common import attach, batches, checkpoint, load_model, pad_batch
from src.utils.io import load_jsonl, save_jsonl, save_yaml
from src.utils.seed import seed_everything


def encode_demo(tok, row):
    tr = Trajectory(row["task_id"], "", 0)
    tr.extend(encode(tok, row["prompt"]), False)
    for turn in row["turns"]:
        tr.extend(encode(tok, turn["assistant"]), True)
        if turn["obs"]:
            tr.extend(encode(tok, turn["obs"]), False)
    return tr


def sft_batch(rows, pad_id, max_len, device):
    ids, attn, mask = pad_batch(rows, pad_id, max_len, device)
    return {
        "input_ids": ids,
        "attention_mask": attn,
        "labels": ids.masked_fill(mask == 0, -100),
    }


def train(cfg):
    seed_everything(cfg["seed"])
    out = Path(cfg["output_dir"])
    save_yaml(out / "config.yaml", cfg)
    base, tok = load_model(cfg["model_name"])
    model = attach(base, cfg, 0.05)
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    train_rows = [encode_demo(tok, r) for r in load_jsonl(cfg["train_path"])]
    val_rows = [encode_demo(tok, solve(t)) for t in load_tasks(cfg["val_path"])]
    optim = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=cfg["lr"]
    )
    bs, acc = cfg["batch_size"], cfg["grad_accum"]
    steps = math.ceil(len(train_rows) / (bs * acc)) * cfg["epochs"]
    schedule = get_cosine_schedule_with_warmup(optim, 0, steps)

    def loss(rows):
        batch = sft_batch(rows, tok.pad_token_id, cfg["max_seq_len"], model.device)
        return model(**batch, use_cache=False).loss

    for epoch in range(cfg["epochs"]):
        random.shuffle(train_rows)
        model.train()
        for group in tqdm(list(batches(train_rows, bs * acc)), desc=f"SFT {epoch + 1}"):
            optim.zero_grad(set_to_none=True)
            for rows in batches(group, bs):
                (loss(rows) * len(rows) / len(group)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            val = sum(
                loss(rows).item() * len(rows) for rows in batches(val_rows, bs)
            ) / len(val_rows)
        save_jsonl(
            out / "metrics.jsonl",
            [{"epoch": epoch + 1, "val_loss": val}],
            append=epoch > 0,
        )
        checkpoint(model, out / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(out / "merged_model")
    tok.save_pretrained(out / "merged_model")
