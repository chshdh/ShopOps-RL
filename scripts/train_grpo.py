#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.grpo_trainer import train
from src.utils.io import load_yaml

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/grpo_main.yaml")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--output_dir")
    for key in [
        "max_steps",
        "num_steps",
        "eval_every",
        "eval_batch_size",
        "max_turns",
        "prompts_per_step",
        "group_size",
        "micro_batch_size",
        "seed",
    ]:
        p.add_argument("--" + key, type=int)
    for key in ["lr", "kl_coef"]:
        p.add_argument("--" + key, type=float)
    args = p.parse_args()
    cfg = load_yaml(args.config)
    for key in (
        "num_steps",
        "eval_every",
        "eval_batch_size",
        "max_turns",
        "prompts_per_step",
        "group_size",
        "micro_batch_size",
        "seed",
        "lr",
        "kl_coef",
    ):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg["output_dir"] = (
        args.output_dir or f"outputs/{cfg['condition']}/seed_{cfg['seed']}"
    )
    train(cfg, args.resume, args.max_steps)
