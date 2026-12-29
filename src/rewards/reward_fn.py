from decimal import Decimal

from src.env.shopops_env import TOOLS


def is_correct(pred, gold):
    return pred is not None and abs(Decimal(str(pred)) - Decimal(str(gold))) <= Decimal(
        "0.01"
    )


def compliant(tr):
    return tr.num_format_errors == 0 and tr.terminated_reason == "answer"


def reward_fn(task, tr, mode="calibrated_shaped"):
    correct = is_correct(tr.final_answer, task.gold_answer)
    calls = [t for t in tr.turns if t["action"].get("kind") == "tool"]
    names = [t["action"]["name"] for t in calls if t["action"]["name"] in TOOLS]
    errors = sum(t["tool_error"] for t in calls)
    count = len(calls)
    outcome = float(correct)
    if mode == "naive_shaped":
        fmt = 0.06 * (len(tr.turns) - tr.num_format_errors)
        tool = 0.08 * len(names)
        argument = 0.06 * (count - errors)
        process = 0.05 * sum(name in ("calculate", "get_policy") for name in names)
    elif mode in ("calibrated_shaped", "outcome_only"):
        fmt = 0.10 if compliant(tr) else max(-0.15, 0.05 - 0.10 * tr.num_format_errors)
        required = set(task.required_tools)
        tool = 0.15 * len(required.intersection(names)) / max(1, len(required))
        argument = (
            max(-0.15, min(0.10, 0.10 * (count - errors) / count - 0.05 * errors))
            if count
            else 0.0
        )
        process = -0.10 * tr.num_duplicate_calls - 0.03 * max(
            0, count - task.oracle_steps
        )
        if correct and count <= task.oracle_steps + 1:
            process += 0.10
        process = max(-0.30, min(0.10, process))
    else:
        raise ValueError(mode)
    total = (
        outcome
        if mode == "outcome_only"
        else round(outcome + fmt + tool + argument + process, 12)
    )
    return {
        "r_total": total,
        "r_outcome": outcome,
        "r_format": fmt,
        "r_tool": tool,
        "r_argument": argument,
        "r_process": process,
        "is_correct": correct,
    }
