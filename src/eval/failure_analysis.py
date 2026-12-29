"""Deterministic primary diagnoses from observed behavior and missing evidence."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

from src.env.shopops_env import TOOLS
from src.utils.io import load_jsonl, save_json, save_jsonl

MODES = (
    "format_error",
    "wrong_tool",
    "bad_arguments",
    "premature_finish",
    "repetitive_loop",
    "reasoning_or_calc_error",
)


def missing(row):
    have = {tuple(f) for f in row["facts_retrieved"]}
    return [f for f in row["required_facts"] if tuple(f) not in have]


def diagnose(row):
    if row["is_correct"]:
        return "success"
    if row["terminated_reason"] == "format_error" or (
        row["num_format_errors"] and row["final_answer"] is None
    ):
        return "format_error"
    if row["num_duplicate_calls"] >= 2 or (
        row["num_duplicate_calls"] and row["terminated_reason"] == "max_turns"
    ):
        return "repetitive_loop"
    calls = [t for t in row["turns"] if t["action"].get("kind") == "tool"]
    if any(t["action"]["name"] not in TOOLS for t in calls):
        return "wrong_tool"
    if any(t["tool_error"] for t in calls):
        return "bad_arguments"
    needed = missing(row)
    if needed:
        if any(
            t["action"]["name"] not in row["required_tools"] + ["calculate"]
            for t in calls
        ):
            return "wrong_tool"
        # A successful call may have selected the wrong customer, order or
        # policy. One of two required facts alone is merely incomplete.
        required = {tuple(f) for f in row["required_facts"]}
        extra = {tuple(f) for f in row["facts_retrieved"]} - required
        missing_types = {name for name, _ in needed}
        if any(name in missing_types for name, _ in extra):
            return "bad_arguments"
        if "list_orders" in missing_types and any(
            t["action"]["name"] == "list_orders" for t in calls
        ):
            return "bad_arguments"
        return "premature_finish"
    return "reasoning_or_calc_error"


def distribution(rows):
    counts = Counter(r["mode"] for r in rows)
    return {
        "failures": len(rows),
        "counts": {m: counts[m] for m in MODES},
        "percentages": {m: 100 * counts[m] / max(1, len(rows)) for m in MODES},
    }


def migration(before, after):
    def index(rows):
        mapping = {r["task_id"]: diagnose(r) for r in rows}
        if len(mapping) != len(rows):
            raise ValueError("Duplicate task IDs")
        return mapping

    a, b = index(before), index(after)
    if a.keys() != b.keys():
        raise ValueError("Compare the same evaluation set")
    labels = (*MODES, "success")
    matrix = {m: dict.fromkeys(labels, 0) for m in labels}
    for key in a:
        matrix[a[key]][b[key]] += 1
    return matrix


def analyze(directory, compare=None):
    directory = Path(directory)
    rows = load_jsonl(directory / "eval_trajectories.jsonl")
    failed = [
        dict(r, mode=diagnose(r), missing_facts=missing(r))
        for r in rows
        if not r["is_correct"]
    ]
    result = {
        "overall": distribution(failed),
        "by_difficulty": {
            d: distribution([r for r in failed if r["difficulty"] == d])
            for d in ("easy", "medium", "hard", "ood")
        },
    }
    save_json(directory / "failure_summary.json", result)
    # Round robin across mode and difficulty so rare categories remain visible.
    buckets = defaultdict(list)
    for r in failed:
        buckets[r["mode"], r["difficulty"]].append(r)
    cases = [r for group in zip_longest(*buckets.values()) for r in group if r][:30]
    save_jsonl(directory / "failure_cases.jsonl", cases)
    lines = ["# Representative failures"]
    for r in cases:
        lines.extend(
            [
                "",
                f"## {r['task_id']} · {r['mode']}",
                "",
                r["question"],
                "",
                f"Gold {r['gold_answer']:.2f} · Prediction {r['final_answer']} · Missing facts `{r['missing_facts']}`",
                "",
                "```text",
            ]
        )
        for t in r["turns"]:
            lines.append(t["raw"])
            if t["obs"] is not None:
                lines.append("<obs>" + json.dumps(t["obs"]) + "</obs>")
        lines.append("```")
    (directory / "failure_cases.md").write_text(
        "\n".join(lines) + "\n", encoding="utf8"
    )
    if compare:
        matrix = migration(load_jsonl(Path(compare) / "eval_trajectories.jsonl"), rows)
        save_json(directory / "migration.json", matrix)
        table = [
            "| From / To | " + " | ".join(matrix) + " |",
            "|---|" + "---:|" * len(matrix),
        ]
        table.extend(
            "| " + m + " | " + " | ".join(map(str, counts.values())) + " |"
            for m, counts in matrix.items()
        )
        (directory / "migration.md").write_text(
            "\n".join(table) + "\n", encoding="utf8"
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("directory")
    p.add_argument("--compare")
    args = p.parse_args()
    analyze(args.directory, args.compare)
