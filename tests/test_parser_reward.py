import pytest
import torch

from src.agent.parser import parse_turn
from src.agent.rollout import BatchedRolloutEngine, Trajectory, truncate_turn
from src.env.task_generator import TEMPLATES, generate_task
from src.rewards.reward_fn import is_correct, reward_fn

THINK = "<think>Check.</think>\n"
CALL = THINK + '<tool>{"name":"calculate","arguments":{"expression":"1/2"}}</tool>'
ANSWER = THINK + "<answer>$ 1,234.50</answer>"


@pytest.mark.parametrize(
    "text,err",
    [
        ("<answer>3</answer>", "missing_or_invalid_tags"),
        (ANSWER + CALL, "both_actions"),
        (THINK + "<tool>oops</tool>", "malformed_json"),
        (THINK + "<tool>[]</tool>", "invalid_tool_schema"),
        (ANSWER + " extra", "missing_or_invalid_tags"),
        (ANSWER.replace("1,234.50", "NaN"), "invalid_number"),
        (ANSWER.replace("1,234.50", "1,2"), "invalid_number"),
        (CALL + CALL, "missing_or_invalid_tags"),
    ],
)
def test_parser_errors(text, err):
    assert parse_turn(text)["error"] == err


def test_parse():
    assert parse_turn(ANSWER)["value"] == 1234.5
    assert parse_turn(CALL)["arguments"] == {"expression": "1/2"}
    assert is_correct(1.01, 1)
    assert not is_correct(None, 0)


class Tokenizer:
    eos_token_id = 1
    pad_token_id = 0

    def encode(self, text, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return "".join(chr(i) if i != 2 else "</answer>\n" for i in ids)


class Scripted(torch.nn.Module):
    def __init__(self, turns):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))
        self.turns = iter(turns)

    def generate(self, input_ids, attention_mask, stopping_criteria, **kwargs):
        assert kwargs["use_cache"] and attention_mask[:, -1].all()
        rows = [list(map(ord, s)) + [1] for s in next(self.turns)]
        width = max(map(len, rows))
        generated = torch.tensor([r + [0] * (width - len(r)) for r in rows])
        out = torch.cat((input_ids, generated), 1)
        assert stopping_criteria(out[:, : input_ids.shape[1] + len(rows[0])], None)[0]
        return out


def test_batched_masking_and_recovery():
    task = generate_task(5)
    model = Scripted([[CALL + "extra", "bad", ANSWER], [CALL, "bad"], [ANSWER]])
    tok = Tokenizer()
    a, b, c = BatchedRolloutEngine(model, tok).run(
        [(task, "prompt"), (task, "p"), (task, "pp")]
    )
    assert a.num_duplicate_calls == 1 and a.final_answer == c.final_answer == 1234.5
    assert len(c.turns) == 1 and len(a.turns) == 3
    assert b.terminated_reason == "format_error" and b.num_format_errors == 2
    text = lambda t, k: tok.decode(
        [i for i, m in zip(t.token_ids, t.loss_mask) if m == k]
    )
    assert text(a, 1) == CALL * 2 + ANSWER
    assert text(a, 0) == "prompt" + '\n<obs>{"result":0.5}</obs>\n' * 2
    assert "FORMAT_ERROR" in text(b, 0)
    assert truncate_turn(tok, [65, 2, 66, 1]) == ([65, 2], "A</answer>")
    assert truncate_turn(tok, [65, 1, 66]) == ([65, 1], "A")


def test_rewards():
    task = generate_task(5, TEMPLATES[1])

    def score(names, correct, mode, errors=0):
        tr = Trajectory(
            task.task_id,
            "easy",
            3,
            final_answer=task.gold_answer if correct else -1,
            terminated_reason="answer",
            num_tool_calls=len(names),
            num_duplicate_calls=len(names) - len(set(names)),
        )
        tr.turns = [
            {"action": {"kind": "tool", "name": n}, "tool_error": i < errors}
            for i, n in enumerate(names)
        ]
        tr.turns.append({"action": {"kind": "answer"}})
        return reward_fn(task, tr, mode)

    names = task.required_tools
    cal, naive, only = "calibrated_shaped", "naive_shaped", "outcome_only"
    solved = score(names, True, cal)
    assert solved["r_total"] == 1.45
    assert score(names, False, cal)["r_total"] == 0.35
    assert score([], True, only)["r_total"] == 1
    assert score(names, False, only) == dict(score(names, False, cal), r_total=0)
    spam = ["calculate"] * 8
    assert (
        score(spam, False, naive)["r_total"]
        == 2.06
        > score(names, True, naive)["r_total"]
    )
    assert score(spam, False, cal)["r_process"] == -0.30
    for i in range(9):
        for errors in range(i + 1):
            failed = score(spam[:i], False, cal, errors)["r_total"]
            assert failed <= 0.35
            assert failed < 0.55 <= solved["r_total"]


@pytest.mark.parametrize("template", TEMPLATES)
def test_oracle_replay(template):
    from src.env.oracle import solve
    from src.training.sft_trainer import encode_demo

    task = generate_task(27, template)
    demo = solve(task)
    model = Scripted([[t["assistant"]] for t in demo["turns"]])
    tok = Tokenizer()
    (tr,) = BatchedRolloutEngine(model, tok).run(
        [(task, demo["prompt"])], do_sample=False
    )
    expert = encode_demo(tok, demo)
    assert tr.token_ids == expert.token_ids and tr.loss_mask == expert.loss_mask
    assert tr.num_tool_calls == task.oracle_steps
    assert set(tr.facts_retrieved) == set(task.required_facts)
    assert reward_fn(task, tr)["r_total"] == 1.45
