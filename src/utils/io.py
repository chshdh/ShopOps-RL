import json
from pathlib import Path

import yaml


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf8"))


def save_yaml(path, obj):
    _write(path, yaml.safe_dump(obj, sort_keys=False))


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def save_json(path, obj):
    _write(path, json.dumps(obj, indent=2, allow_nan=False) + "\n")


def load_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf8")


def save_jsonl(path, rows, append=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a" if append else "w", encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, allow_nan=False) + "\n")
