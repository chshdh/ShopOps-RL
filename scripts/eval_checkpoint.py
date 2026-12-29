#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env.task_generator import load_tasks
from src.eval.evaluator import evaluate
from src.eval.failure_analysis import analyze
from src.training.common import load_model
from src.utils.seed import seed_everything

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Merged SFT model or original base")
    p.add_argument("--adapter", help="GRPO LoRA checkpoint")
    p.add_argument("--output", required=True)
    p.add_argument("--data", default="data/eval_fixed.jsonl")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--max_turns", type=int, default=10)
    p.add_argument("--max_new_tokens_per_turn", type=int, default=256)
    p.add_argument("--compare", help="Baseline evaluation directory")
    args = p.parse_args()
    seed_everything(42)
    model, tok = load_model(args.model, args.adapter)
    summary = evaluate(
        model,
        tok,
        load_tasks(args.data),
        args.output,
        args.batch_size,
        max_turns=args.max_turns,
        max_new_tokens_per_turn=args.max_new_tokens_per_turn,
    )
    analyze(args.output, args.compare)
    print(summary["overall"])
