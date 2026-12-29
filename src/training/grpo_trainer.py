"""Multi-turn GRPO. Each trajectory, including short failures, gets equal weight."""

import random
import time
from pathlib import Path
from statistics import mean, pstdev

import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict
from torch.utils.checkpoint import checkpoint as recompute
from tqdm import trange
from transformers import get_cosine_schedule_with_warmup

from src.agent.prompt import prompt_for
from src.agent.rollout import BatchedRolloutEngine
from src.env.task_generator import load_tasks
from src.eval.evaluator import evaluate
from src.rewards.reward_fn import compliant, reward_fn
from src.training.common import attach, batches, checkpoint, load_model, pad_batch
from src.utils.io import load_jsonl, save_jsonl, save_yaml
from src.utils.seed import seed_everything


def advantages(rewards, group_size):
    groups = torch.as_tensor(rewards, dtype=torch.float32).reshape(-1, group_size)
    std = groups.std(dim=1, keepdim=True, unbiased=False)
    flat = std < 1e-6
    adv = (groups - groups.mean(dim=1, keepdim=True)) / (std + 1e-6)
    return adv.masked_fill(flat, 0).clamp(-5, 5).flatten(), flat.sum().item()


def masked_mean(values, mask):
    return (values * mask).sum(1) / mask.sum(1).clamp(min=1)


def surrogate(new, old, ref, adv, mask, eps, kl_coef):
    ratio = torch.exp(new - old)
    clipped = ratio.clamp(1 - eps, 1 + eps)
    pg = -torch.minimum(ratio * adv[:, None], clipped * adv[:, None])
    diff = (ref - new).clamp(-20, 20)
    kl = torch.exp(diff) - diff - 1
    stats = {"pg_loss": pg, "kl_mean": kl, "clip_frac": (ratio != clipped).float()}
    return masked_mean(pg + kl_coef * kl, mask), {
        k: masked_mean(v.detach(), mask) for k, v in stats.items()
    }


def token_stats(model, batch, entropy=False):
    """Project only supervised hidden states in chunks to bound Qwen vocabulary memory."""
    ids, attn, mask = batch
    base = model.get_base_model()
    hidden = base.model(
        input_ids=ids, attention_mask=attn, use_cache=False
    ).last_hidden_state
    active = mask[:, 1:].bool()
    if not active.any():
        zeros = torch.zeros_like(active, dtype=torch.float32)
        return zeros, zeros
    selected = hidden[:, :-1][active]
    targets = ids[:, 1:][active]

    def project(x, y):
        logp = base.lm_head(x).float().log_softmax(-1)
        chosen = logp.gather(-1, y[:, None]).squeeze(-1)
        with torch.no_grad():
            ent = -(logp.exp() * logp).sum(-1) if entropy else torch.zeros_like(chosen)
        return chosen, ent

    parts = []
    for x, y in zip(selected.split(128), targets.split(128)):
        parts.append(
            recompute(project, x, y, use_reentrant=False)
            if torch.is_grad_enabled()
            else project(x, y)
        )

    def scatter(values):
        return torch.zeros_like(active, dtype=torch.float32).masked_scatter(
            active, torch.cat(values)
        )

    return tuple(scatter(v) for v in zip(*parts))


def update(model, trajectories, adv, optim, schedule, pad_id, cfg):
    device = model.device
    micro = cfg["micro_batch_size"]
    inputs = [
        pad_batch(rows, pad_id, cfg["max_seq_len"], device)
        for rows in batches(trajectories, micro)
    ]
    model.eval()
    with torch.no_grad():
        old = [token_stats(model, b)[0] for b in inputs]
        with model.disable_adapter():
            ref = [token_stats(model, b)[0] for b in inputs]

    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.train()
    stats = {}
    total = len(trajectories)
    for _ in range(cfg["ppo_epochs"]):
        optim.zero_grad(set_to_none=True)
        for i, b in enumerate(inputs):
            new, ent = token_stats(model, b, entropy=True)
            mask = b[2][:, 1:]
            a = adv[i * micro : i * micro + len(new)].to(device)
            loss, values = surrogate(
                new, old[i], ref[i], a, mask, cfg["clip_eps"], cfg["kl_coef"]
            )
            (loss.sum() / total).backward()
            values["entropy_mean"] = masked_mean(ent, mask)
            for key, v in values.items():
                stats[key] = stats.get(key, 0) + v.sum()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        schedule.step()
    optim.zero_grad(set_to_none=True)
    return {k: v.item() / (total * cfg["ppo_epochs"]) for k, v in stats.items()}


def summarize(trajs, scores, zero, groups):
    totals = [s["r_total"] for s in scores]
    components = {
        k: mean(s[k] for s in scores)
        for k in ("r_outcome", "r_format", "r_tool", "r_argument", "r_process")
    }
    calls = sum(t.num_tool_calls for t in trajs)
    return dict(
        **components,
        reward_total_mean=mean(totals),
        reward_total_std=pstdev(totals),
        success_rate=components["r_outcome"],
        avg_tool_calls=calls / len(trajs),
        format_compliance_rate=mean(compliant(t) for t in trajs),
        duplicate_call_rate=sum(t.num_duplicate_calls for t in trajs) / max(1, calls),
        zero_adv_group_frac=zero / groups,
    )


def _save_state(path, model, optim, schedule, rng, step, best, cfg):
    state = {
        "adapter": get_peft_model_state_dict(model, save_embedding_layers=False),
        "optimizer": optim.state_dict(),
        "schedule": schedule.state_dict(),
        "rng": rng.getstate(),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "step": step,
        "best": best,
        "config": cfg,
    }
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def train(cfg, resume=False, max_steps=None):
    seed_everything(cfg["seed"])
    rng = random.Random(cfg["seed"])
    out = Path(cfg["output_dir"])
    state_path, metrics = out / "state.pt", out / "metrics.jsonl"
    train_tasks, val = load_tasks(cfg["train_path"]), load_tasks(cfg["val_path"])
    base, tok = load_model(cfg["init_model_path"])
    model = attach(base, cfg, 0.0)
    optim = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=cfg["lr"]
    )
    schedule = get_cosine_schedule_with_warmup(
        optim, 0, cfg["num_steps"] * cfg["ppo_epochs"]
    )
    start, best = 0, -1.0
    if resume:
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config"] != cfg:
            raise ValueError("Resume with the original configuration")
        set_peft_model_state_dict(model, state["adapter"])
        optim.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        rng.setstate(state["rng"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state_all(state["cuda"])
        start, best = state["step"], state["best"]
        save_jsonl(metrics, [r for r in load_jsonl(metrics) if r["step"] <= start])
        del state
    save_yaml(out / "config.yaml", cfg)
    engine = BatchedRolloutEngine(
        model,
        tok,
        cfg["max_turns"],
        cfg["max_new_tokens_per_turn"],
        cfg["temperature"],
        cfg["top_p"],
    )
    groups, size = cfg["prompts_per_step"], cfg["group_size"]
    end = min(max_steps or cfg["num_steps"], cfg["num_steps"])
    for step in trange(start + 1, end + 1, desc="GRPO"):
        begin = time.monotonic()
        tasks = [t for t in rng.sample(train_tasks, groups) for _ in range(size)]
        model.gradient_checkpointing_disable()
        model.eval()
        trajs = engine.run([(t, prompt_for(t)) for t in tasks])
        scores = [
            reward_fn(t, tr, cfg["reward_mode"])
            for t, tr in zip(tasks, trajs, strict=True)
        ]
        adv, zero = advantages([s["r_total"] for s in scores], size)
        torch.cuda.empty_cache()
        row = dict(step=step, **summarize(trajs, scores, zero, groups))
        row["truncation_rate"] = mean(
            len(t.token_ids) > cfg["max_seq_len"] for t in trajs
        )
        row.update(update(model, trajs, adv, optim, schedule, tok.pad_token_id, cfg))
        if step % cfg["eval_every"] == 0 or step == end:
            model.gradient_checkpointing_disable()
            summary = evaluate(
                model,
                tok,
                val,
                batch_size=cfg.get("eval_batch_size", 16),
                max_turns=cfg["max_turns"],
                max_new_tokens_per_turn=cfg["max_new_tokens_per_turn"],
            )
            score = row["val_success_rate"] = summary["overall"]["success_rate"]
            if score > best:
                best = score
                checkpoint(model, out / "best")
        row["wall_time_sec"] = time.monotonic() - begin
        save_jsonl(metrics, [row], append=step > 1)
        _save_state(state_path, model, optim, schedule, rng, step, best, cfg)
    checkpoint(model, out / "final")
