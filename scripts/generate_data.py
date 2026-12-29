#!/usr/bin/env python3
import sys
from argparse import ArgumentParser
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.env.oracle import solve
from src.env.task_generator import TEMPLATES, generate_task
from src.utils.io import save_jsonl


def generate_data(output="data"):
    for split, base, counts in [
        ("train", 10000, (400, 400, 400, 0)),
        ("val", 20000, (34, 33, 33, 0)),
        ("eval_fixed", 30000, (50, 50, 50, 50)),
        ("sft_train", 40000, (80, 80, 80, 0)),
    ]:
        rows = []
        for level, count in enumerate(counts):
            for i in range(count):
                template = TEMPLATES[2 * level + (i % 2 if level < 3 else 0)]
                task = generate_task(base + len(rows), template)
                demo = solve(task)
                rows.append(demo if split == "sft_train" else asdict(task))
        save_jsonl(Path(output) / (split + ".jsonl"), rows)
        print(f"{split}: {len(rows)} oracle-verified examples")


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", default="data")
    generate_data(parser.parse_args().output)
