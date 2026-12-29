"""Aggregate independent seeds by actual training step, with population SD."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.eval.failure_analysis import MODES
from src.utils.io import load_json, load_jsonl

LABELS = {
    "sft": "SFT",
    "main": "Main · calibrated",
    "outcome_only": "Outcome only",
    "naive_shaped": "Naive shaping",
    "base_rl": "Base RL",
}
COLORS = dict(zip(LABELS, ["#616774", "#146c67", "#2563b0", "#cb5329", "#8c49a4"]))


def collect(root):
    runs = {}
    for name in LABELS:
        folder = root / name
        paths = [folder] if name == "sft" else sorted(folder.glob("seed_*"))
        for path in paths:
            if not (path / "eval_summary.json").exists():
                continue
            history = [] if name == "sft" else load_jsonl(path / "metrics.jsonl")
            runs.setdefault(name, []).append(
                (
                    history,
                    load_json(path / "eval_summary.json"),
                    load_json(path / "failure_summary.json"),
                )
            )
    if not runs:
        raise ValueError(f"No evaluated runs under {root}")
    return runs


def plot(root="outputs", output="results"):
    runs = collect(Path(root))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"axes.spines.right": False, "axes.spines.top": False, "font.size": 10}
    )

    def finish(fig, axes, name):
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(
                handles, labels, loc="upper center", ncol=len(labels), frameon=False
            )
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.5 / fig.get_figheight()))
        fig.savefig(output / (name + ".png"), dpi=300, bbox_inches="tight")
        plt.close(fig)

    def curves(name, fields, exclude=()):
        fig, axs = plt.subplots(
            len(fields) // 2, 2, figsize=(11, len(fields) * 1.8), squeeze=False
        )
        for ax, (field, title) in zip(axs.flat, fields):
            for condition, seeds in runs.items():
                if condition == "sft" or condition in exclude:
                    continue
                by_step = {}
                for history, _, _ in seeds:
                    for row in history:
                        value = (
                            row[field]
                            if field != "shaping"
                            else row["reward_total_mean"] - row["r_outcome"]
                        )
                        by_step.setdefault(row["step"], []).append(value)
                x = sorted(by_step)
                y, sd = [
                    np.array([fn(by_step[k]) for k in x]) for fn in (np.mean, np.std)
                ]
                ax.plot(x, y, label=LABELS[condition], color=COLORS[condition], lw=1.6)
                ax.fill_between(x, y - sd, y + sd, color=COLORS[condition], alpha=0.14)
            ax.set(title=title, xlabel="GRPO step")
            ax.grid(alpha=0.18)
        finish(fig, axs.flat, name)

    curves(
        "learning",
        [("reward_total_mean", "Total reward"), ("success_rate", "Success rate")],
    )
    curves(
        "components",
        [
            ("r_" + k, k.title())
            for k in ("outcome", "format", "tool", "argument", "process")
        ]
        + [("zero_adv_group_frac", "Zero-advantage group fraction")],
    )
    curves(
        "shortcuts",
        [
            ("avg_tool_calls", "Tool calls per trajectory"),
            ("duplicate_call_rate", "Duplicate call fraction"),
            ("shaping", "Reward above outcome"),
            ("success_rate", "Outcome accuracy"),
        ],
        ("base_rl",),
    )

    def bars(ax, keys, read, title, labels):
        width = 0.82 / len(runs)
        x = np.arange(len(keys))
        for i, (name, seeds) in enumerate(runs.items()):
            vals = np.array(
                [
                    [read(summary, fail, key) for key in keys]
                    for _, summary, fail in seeds
                ],
                dtype=float,
            )
            ax.bar(
                x + width * (i - (len(runs) - 1) / 2),
                vals.mean(0),
                width,
                yerr=vals.std(0),
                capsize=2,
                label=LABELS[name],
                color=COLORS[name],
            )
        ax.set_xticks(x, labels)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.18)

    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for ax, group, title in zip(
        axs,
        ["by_difficulty", "by_oracle_steps"],
        ["Accuracy by difficulty", "Accuracy by oracle calls"],
    ):
        keys = list(next(iter(runs.values()))[0][1][group])
        bars(
            ax,
            keys,
            lambda s, f, k, group=group: s[group][k]["success_rate"],
            title,
            [k.upper() if k == "ood" else k.title() for k in keys],
        )
        ax.set_ylim(0, 1.05)
    finish(fig, axs, "fixed_eval")
    fig, ax = plt.subplots(figsize=(12, 4))
    bars(
        ax,
        MODES,
        lambda s, f, k: f["overall"]["percentages"][k],
        "Share of failures (%)",
        ["Format", "Wrong tool", "Arguments", "Premature", "Loop", "Reasoning / math"],
    )
    finish(fig, [ax], "failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="outputs")
    parser.add_argument("--output", default="results")
    plot(**vars(parser.parse_args()))
