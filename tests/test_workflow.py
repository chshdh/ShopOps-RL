"""Offline integration checks using a local, randomly initialized Qwen2."""

from dataclasses import asdict

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

from src.env.oracle import solve
from src.env.task_generator import generate_task
from src.eval.evaluator import evaluate
from src.eval.failure_analysis import MODES, analyze, diagnose, migration
from src.eval.plot_results import plot
from src.training.common import load_model
from src.training.grpo_trainer import train as grpo
from src.training.sft_trainer import train as sft
from src.utils.io import load_json, load_jsonl, load_yaml, save_jsonl


def test_workflow(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    torch.set_num_threads(1)
    raw = Tokenizer(
        models.WordLevel(
            {
                "[PAD]": 0,
                "[EOS]": 1,
                "[UNK]": 2,
                "think": 3,
                "answer": 4,
                "tool": 5,
                "obs": 6,
                "order": 7,
            },
            unk_token="[UNK]",
        )
    )
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="[PAD]", eos_token="[EOS]", unk_token="[UNK]"
    )
    base = str(tmp_path / "base")
    tokenizer.save_pretrained(base)
    Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=8,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            eos_token_id=1,
            pad_token_id=0,
            bos_token_id=1,
        )
    ).save_pretrained(base)
    tasks = [generate_task(i) for i in range(2)]
    data, demos = str(tmp_path / "tasks.jsonl"), str(tmp_path / "demos.jsonl")
    save_jsonl(data, [asdict(t) for t in tasks])
    save_jsonl(demos, [solve(t) for t in tasks])
    merged = str(tmp_path / "sft" / "merged_model")
    sft(
        dict(
            load_yaml("configs/sft.yaml"),
            model_name=base,
            epochs=1,
            train_path=demos,
            val_path=data,
            output_dir=str(tmp_path / "sft"),
        )
    )
    out = tmp_path / "main" / "seed_42"
    cfg = dict(
        load_yaml("configs/grpo_main.yaml"),
        init_model_path=merged,
        train_path=data,
        val_path=data,
        output_dir=str(out),
        num_steps=2,
        prompts_per_step=1,
        group_size=2,
        max_turns=2,
        max_new_tokens_per_turn=4,
    )
    grpo(cfg, max_steps=1)
    grpo(cfg, resume=True)
    metrics = load_jsonl(out / "metrics.jsonl")
    assert [m["step"] for m in metrics] == [1, 2]
    assert all(m["zero_adv_group_frac"] == 1 for m in metrics)
    assert (out / "final" / "adapter_model.safetensors").exists()
    model, tok = load_model(merged, out / "best")
    summary = evaluate(model, tok, tasks, out, max_new_tokens_per_turn=4)
    assert summary["id"]["count"] == 2
    failures = analyze(out, out)
    assert failures["overall"]["counts"]["format_error"] == 2
    assert load_json(out / "migration.json")["format_error"]["format_error"] == 2
    assert len(load_jsonl(out / "failure_cases.jsonl")) == 2
    plot(tmp_path, tmp_path / "plots")
    assert len(list((tmp_path / "plots").glob("*.png"))) == 5


def test_diagnoses():
    row = {
        "task_id": "a",
        "is_correct": False,
        "terminated_reason": "answer",
        "num_format_errors": 0,
        "final_answer": 0,
        "num_duplicate_calls": 0,
        "turns": [],
        "required_facts": [("get_order_details", "A")],
        "facts_retrieved": [],
        "required_tools": ["get_order_details"],
    }
    cases = [
        dict(row, terminated_reason="format_error"),
        dict(
            row,
            turns=[{"action": {"kind": "tool", "name": "fake"}, "tool_error": True}],
        ),
        dict(
            row,
            turns=[
                {
                    "action": {"kind": "tool", "name": "get_order_details"},
                    "tool_error": True,
                }
            ],
        ),
        row,
        dict(row, num_duplicate_calls=3),
        dict(row, facts_retrieved=row["required_facts"]),
    ]
    assert tuple(map(diagnose, cases)) == MODES
    assert (
        migration([row], [dict(row, is_correct=True)])["premature_finish"]["success"]
        == 1
    )
    assert (
        diagnose(dict(row, facts_retrieved=[("get_order_details", "B")]))
        == "bad_arguments"
    )
    assert (
        diagnose(
            dict(
                row,
                required_facts=[("get_policy", "A"), ("get_policy", "B")],
                facts_retrieved=[("get_policy", "A")],
                required_tools=["get_policy"],
                turns=[
                    {
                        "action": {"kind": "tool", "name": "get_policy"},
                        "tool_error": False,
                    }
                ],
            )
        )
        == "premature_finish"
    )
