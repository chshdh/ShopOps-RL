from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from src.agent.prompt import prompt_for
from src.agent.rollout import BatchedRolloutEngine
from src.rewards.reward_fn import compliant, reward_fn
from src.training.common import batches
from src.utils.io import save_json, save_jsonl


def summarize(rows):
    def group(items):
        return {
            "count": len(items),
            "success_rate": mean(r["is_correct"] for r in items) if items else None,
            "avg_tool_calls": mean(r["num_tool_calls"] for r in items)
            if items
            else None,
            "format_compliance_rate": mean(r["compliant"] for r in items)
            if items
            else None,
        }

    return {
        "overall": group(rows),
        "id": group([r for r in rows if r["difficulty"] != "ood"]),
        "by_difficulty": {
            d: group([r for r in rows if r["difficulty"] == d])
            for d in ("easy", "medium", "hard", "ood")
        },
        "ood": group([r for r in rows if r["difficulty"] == "ood"]),
        "by_oracle_steps": {
            str(n): group([r for r in rows if r["oracle_steps"] == n])
            for n in sorted(Counter(r["oracle_steps"] for r in rows))
        },
    }


def evaluate(
    model,
    tok,
    tasks,
    output=None,
    batch_size=16,
    max_turns=8,
    max_new_tokens_per_turn=192,
):
    engine = BatchedRolloutEngine(
        model, tok, max_turns, max_new_tokens_per_turn, temperature=0
    )
    rows = []
    for chunk in batches(tasks, batch_size):
        trajs = engine.run([(t, prompt_for(t)) for t in chunk], do_sample=False)
        for task, tr in zip(chunk, trajs, strict=True):
            rows.append(
                dict(
                    **asdict(tr),
                    **reward_fn(task, tr),
                    gold_answer=task.gold_answer,
                    question=task.question,
                    template=task.template,
                    required_facts=task.required_facts,
                    required_tools=task.required_tools,
                    compliant=compliant(tr),
                )
            )
    summary = summarize(rows)
    if output:
        save_jsonl(Path(output) / "eval_trajectories.jsonl", rows)
        save_json(Path(output) / "eval_summary.json", summary)
    return summary
