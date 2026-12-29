from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_model(path, adapter=None):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=dtype).to(device)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter)
    return model, tok


def attach(model, cfg, dropout):
    lora = LoraConfig(
        task_type="CAUSAL_LM",
        r=cfg["lora_r"],
        lora_alpha=cfg["lora_alpha"],
        lora_dropout=dropout,
        target_modules=TARGETS,
    )
    return get_peft_model(model, lora)


def checkpoint(model, path):
    path = Path(path)
    model.save_pretrained(path, save_embedding_layers=False)


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def pad_batch(rows, pad_id, max_len, device):
    length = min(max_len, max(len(t.token_ids) for t in rows))
    ids = torch.full((len(rows), length), pad_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    attention = torch.zeros_like(ids)
    for i, tr in enumerate(rows):
        seq = tr.token_ids[:length]
        ids[i, : len(seq)] = torch.tensor(seq)
        mask[i, : len(seq)] = torch.tensor(tr.loss_mask[:length])
        attention[i, : len(seq)] = 1
    return tuple(t.to(device) for t in (ids, attention, mask))
