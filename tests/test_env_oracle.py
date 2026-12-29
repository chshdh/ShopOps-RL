from collections import Counter

import pytest

from src.env.oracle import solve
from src.env.shopops_env import ShopOpsEnv, calculate
from src.env.task_generator import TEMPLATES, generate_task, load_tasks
from src.utils.io import load_jsonl


@pytest.mark.parametrize("template", TEMPLATES)
def test_oracle(template):
    for seed in range(60):
        task = generate_task(seed, template)
        assert task == generate_task(seed, template)
        demo = solve(task)
        assert demo["gold_answer"] == task.gold_answer
        assert len(demo["turns"]) == task.oracle_steps + 1 <= 9
    assert task.policies != generate_task(seed + 1, template).policies


def test_splits():
    seeds = set()
    for name, counts in [
        ("train", [400, 400, 400, 0]),
        ("val", [34, 33, 33, 0]),
        ("eval_fixed", [50] * 4),
    ]:
        tasks = load_tasks(f"data/{name}.jsonl")
        assert [
            sum(t.difficulty == d for t in tasks)
            for d in ("easy", "medium", "hard", "ood")
        ] == counts
        for task in tasks:
            seed = task.task_id.split("-")[-1]
            assert seed not in seeds
            seeds.add(seed)
    demos = load_jsonl("data/sft_train.jsonl")
    assert Counter(d["template"] for d in demos) == dict.fromkeys(TEMPLATES[:6], 40)
    for d in demos:
        seed = d["task_id"].split("-")[-1]
        assert seed not in seeds
        seeds.add(seed)
        assert d == solve(generate_task(int(seed), d["template"]))


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os')",
        "x",
        "True",
        "[1][0]",
        "(1).__class__",
        "min(x=2)",
        "2**11",
        "2**-30",
        "1/0",
        "'x'*5",
        "abs()",
        "1e999",
        "2**(2**10)",
        "1+" * 600 + "1",
        "(lambda:2)()",
        "round(2,999)",
    ],
)
def test_unsafe(expr):
    assert "error" in calculate(expr)


def test_tools():
    assert calculate("round(-2 ** 2 + abs(-4) + min(5, +3)*max(4,2)/7,3)") == {
        "result": 1.714
    }
    assert calculate("1/3") == {"result": 0.3333}
    t = generate_task(6, TEMPLATES[-1])
    env = ShopOpsEnv(t)
    u = env.find_user(t.query.upper())
    assert env.find_user(u["email"][:-4]) == u
    assert env.find_user("absent") == {"error": "USER_NOT_FOUND"}
    assert len(env.list_orders(u["user_id"], "delayed")) == 2
    assert len(env.list_orders(u["user_id"])) >= 6
    for obs in [
        env.get_order_details("absent"),
        env.get_policy("x"),
        env.list_orders("absent"),
        env.execute("execute", {}),
        env.execute("find_user", {}),
        env.execute("calculate", {"expression": 2}),
    ]:
        assert "error" in obs
