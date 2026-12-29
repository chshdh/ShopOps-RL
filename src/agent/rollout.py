import json
import re
from dataclasses import dataclass, field

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from src.agent.parser import parse_turn
from src.agent.prompt import observation
from src.env.shopops_env import ShopOpsEnv, retrieved_facts

END = re.compile("</tool>|</answer>")
FORMAT = {
    "error": "FORMAT_ERROR",
    "message": "Expected <think>...</think><tool>{...}</tool> or <think>...</think><answer>NUMBER</answer>",
}


@dataclass
class Trajectory:
    task_id: str
    difficulty: str
    oracle_steps: int
    token_ids: list = field(default_factory=list)
    loss_mask: list = field(default_factory=list)
    turns: list = field(default_factory=list)
    final_answer: float | None = None
    terminated_reason: str = "max_turns"
    num_tool_calls: int = 0
    num_format_errors: int = 0
    num_duplicate_calls: int = 0
    facts_retrieved: list = field(default_factory=list)

    def extend(self, ids, train):
        self.token_ids.extend(ids)
        self.loss_mask.extend([int(train)] * len(ids))


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False)


def _decode(tok, ids):
    return tok.decode(
        ids, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )


def truncate_turn(tok, ids):
    """Keep the first closing token, including any suffix fused into that token."""
    if tok.eos_token_id in ids:
        ids = ids[: ids.index(tok.eos_token_id) + 1]
    raw = _decode(tok, ids)
    end = END.search(raw)
    if end:
        lo, hi = 1, len(ids)
        while lo < hi:
            mid = (lo + hi) // 2
            if END.search(_decode(tok, ids[:mid])):
                hi = mid
            else:
                lo = mid + 1
        return ids[:hi], raw[: end.end()]
    if ids and ids[-1] == tok.eos_token_id:
        raw = _decode(tok, ids[:-1])
    return ids, raw


class TurnStop(StoppingCriteria):
    """HF tracks finished rows and pads them until the last live row stops."""

    def __init__(self, tok, start):
        self.tok, self.start = tok, start

    def __call__(self, input_ids, scores, **kwargs):
        # ASCII delimiters span at most nine byte tokens in the Qwen tokenizer.
        suffix = input_ids[:, max(self.start, input_ids.size(1) - 10) :].tolist()
        flags = [
            row[-1] == self.tok.eos_token_id or bool(END.search(_decode(self.tok, row)))
            for row in suffix
        ]
        return torch.tensor(flags, device=input_ids.device)


class BatchedRolloutEngine:
    def __init__(
        self,
        model,
        tokenizer,
        max_turns=8,
        max_new_tokens_per_turn=192,
        temperature=0.8,
        top_p=0.95,
    ):
        self.model, self.tok = model, tokenizer
        self.max_turns, self.max_new = max_turns, max_new_tokens_per_turn
        self.temperature, self.top_p = temperature, top_p

    @torch.no_grad()
    def _generate(self, seqs, do_sample):
        device = next(self.model.parameters()).device
        width = max(map(len, seqs))
        pad = self.tok.pad_token_id
        ids = torch.tensor([[pad] * (width - len(s)) + s for s in seqs], device=device)
        mask = torch.tensor(
            [[0] * (width - len(s)) + [1] * len(s) for s in seqs], device=device
        )
        sampling = (
            {"temperature": self.temperature, "top_p": self.top_p, "top_k": 0}
            if do_sample
            else {}
        )
        result = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            use_cache=True,
            do_sample=do_sample,
            max_new_tokens=self.max_new,
            pad_token_id=pad,
            eos_token_id=self.tok.eos_token_id,
            stopping_criteria=StoppingCriteriaList([TurnStop(self.tok, width)]),
            **sampling,
        )
        return [truncate_turn(self.tok, row) for row in result[:, width:].tolist()]

    def run(self, items, do_sample=True):
        self.model.eval()
        envs, trajs = [], []
        for task, prompt in items:
            envs.append(ShopOpsEnv(task))
            tr = Trajectory(task.task_id, task.difficulty, task.oracle_steps)
            tr.extend(encode(self.tok, prompt), False)
            trajs.append(tr)
        active = list(range(len(trajs)))
        seen = [set() for _ in trajs]
        for _ in range(self.max_turns):
            if not active:
                break
            outputs = self._generate([trajs[i].token_ids for i in active], do_sample)
            remaining = []
            for idx, (ids, raw) in zip(active, outputs, strict=True):
                tr = trajs[idx]
                tr.extend(ids, True)
                action = parse_turn(raw)
                log = {
                    "raw": raw,
                    "action": action,
                    "format_error": "error" in action,
                    "tool_error": False,
                    "duplicate": False,
                    "obs": None,
                }
                tr.turns.append(log)
                if log["format_error"]:
                    tr.num_format_errors += 1
                    obs = FORMAT
                    if len(tr.turns) > 1 and tr.turns[-2]["format_error"]:
                        tr.terminated_reason = "format_error"
                elif action["kind"] == "answer":
                    tr.final_answer = action["value"]
                    tr.terminated_reason = "answer"
                    continue
                else:
                    name, args = action["name"], action["arguments"]
                    tr.num_tool_calls += 1
                    key = (name, json.dumps(args, sort_keys=True))
                    log["duplicate"] = key in seen[idx]
                    tr.num_duplicate_calls += int(log["duplicate"])
                    seen[idx].add(key)
                    obs = envs[idx].execute(name, args)
                    log["tool_error"] = isinstance(obs, dict) and "error" in obs
                    for fact in retrieved_facts(name, args, obs):
                        if fact not in tr.facts_retrieved:
                            tr.facts_retrieved.append(fact)
                log["obs"] = obs
                feedback = (
                    "\n<obs>" + json.dumps(obs) + "</obs>\n"
                    if obs is FORMAT
                    else observation(obs)
                )
                tr.extend(encode(self.tok, feedback), False)
                if tr.terminated_reason != "format_error":
                    remaining.append(idx)
            active = remaining
        return trajs
