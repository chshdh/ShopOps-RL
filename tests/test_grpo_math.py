import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from src.agent.rollout import Trajectory
from src.training.common import attach, pad_batch
from src.training.grpo_trainer import advantages, surrogate, token_stats, update
from src.training.sft_trainer import encode_demo, sft_batch


def tiny():
    torch.manual_seed(12)
    torch.set_num_threads(1)
    model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=128,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            tie_word_embeddings=True,
        )
    )
    return attach(model, {"lora_r": 2, "lora_alpha": 4}, 0.0)


def test_groups():
    a, zero = advantages([1, 1, 0, 2, 5, 5], 2)
    assert zero == 2
    torch.testing.assert_close(a, torch.tensor([0.0, 0.0, -1.0, 1.0, 0.0, 0.0]))
    a, zero = advantages([3], 1)
    assert zero == 1 and a.item() == 0


def test_token_mask_gradients():
    class Tok:
        def encode(self, s, add_special_tokens):
            return list(map(ord, s))

    demo = {
        "task_id": "x",
        "prompt": "ask",
        "turns": [
            {"assistant": "call", "obs": "<obs>42</obs>"},
            {"assistant": "yes", "obs": ""},
        ],
    }
    tr = encode_demo(Tok(), demo)
    assert tr.loss_mask == [0] * 3 + [1] * 4 + [0] * 13 + [1] * 3
    model = tiny()
    b = sft_batch([tr], 0, 100, "cpu")
    out = model(**b, use_cache=False)
    out.logits.retain_grad()
    out.loss.backward()
    grad = out.logits.grad[:, :-1].abs().sum(-1)
    assert torch.equal(grad > 0, b["labels"][:, 1:] != -100)
    vals = torch.randn(1, len(tr.token_ids) - 1, requires_grad=True)
    mask = torch.tensor([tr.loss_mask])[:, 1:]
    loss, stats = surrogate(
        vals, vals.detach(), vals.detach(), torch.ones(1), mask, 0.2, 0.02
    )
    loss.sum().backward()
    assert stats["kl_mean"].item() == 0
    assert torch.equal(vals.grad != 0, mask.bool())


def test_real_update():
    model = tiny()
    rows = [
        Trajectory("x", "easy", 2, [1, 2, i, 4, 5 + i][:size], [0, 0, 1, 0, 1][:size])
        for i, size in [(3, 5), (4, 4), (5, 5)]
    ]
    b = pad_batch(rows, 0, 20, "cpu")
    with torch.no_grad():
        old, _ = token_stats(model, b)
        full = model(input_ids=b[0], attention_mask=b[1]).logits[:, :-1].log_softmax(-1)
        expected = full.gather(-1, b[0][:, 1:, None]).squeeze(-1) * b[2][:, 1:]
        torch.testing.assert_close(old, expected)
    optim = torch.optim.AdamW(model.parameters(), lr=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lambda _: 1)
    cfg = {
        "micro_batch_size": 2,
        "ppo_epochs": 1,
        "max_seq_len": 20,
        "clip_eps": 0.2,
        "kl_coef": 0.02,
    }
    stats = update(model, rows, torch.tensor([-1.0, 0.0, 1.0]), optim, sched, 0, cfg)
    assert (
        stats["kl_mean"] == 0 and stats["entropy_mean"] > 0 and stats["clip_frac"] == 0
    )
    assert all(torch.isfinite(p).all() for p in model.parameters())
    with torch.no_grad():
        new, _ = token_stats(model, b)
        assert not torch.allclose(new, old)
        with model.disable_adapter():
            ref, _ = token_stats(model, b)
        torch.testing.assert_close(ref, old)


def test_clipping_sign_and_equal_trajectory_weight():
    old = torch.zeros(2, 3)
    new = torch.tensor([[2.0, 0.5, 1.0], [0.5, 2.0, 2.0]]).log()
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    loss, stats = surrogate(new, old, new, torch.tensor([1.0, -1.0]), mask, 0.2, 0.02)
    torch.testing.assert_close(loss, torch.tensor([-0.85, 0.8]))
    torch.testing.assert_close(loss.mean(), torch.tensor(-0.025))
    torch.testing.assert_close(stats["clip_frac"], torch.ones(2))
    _, stats = surrogate(new, old, new + 100, torch.zeros(2), mask, 0.2, 0.02)
    torch.testing.assert_close(
        stats["kl_mean"], torch.full((2,), torch.exp(torch.tensor(20.0)).item() - 21)
    )


def test_token_stats_empty_active_mask():
    model = tiny()
    row = Trajectory("empty", "easy", 2, [1, 2, 3], [0, 0, 0])
    b = pad_batch([row], 0, 20, "cpu")
    with torch.no_grad():
        lp, ent = token_stats(model, b, entropy=True)
    assert lp.shape == (1, 2) and ent.shape == (1, 2)
    assert torch.all(lp == 0) and torch.all(ent == 0)
