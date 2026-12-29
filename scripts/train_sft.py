#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.training.sft_trainer import train
from src.utils.io import load_yaml

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/sft.yaml")
    train(load_yaml(p.parse_args().config))
