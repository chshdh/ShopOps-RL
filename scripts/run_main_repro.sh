#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/generate_data.py
python scripts/eval_checkpoint.py --model Qwen/Qwen2.5-1.5B --output outputs/base_zero
python scripts/train_sft.py
sft=outputs/sft/merged_model
python scripts/eval_checkpoint.py --model "$sft" --output outputs/sft --compare outputs/base_zero
for condition in main "$@"; do
    model=$sft
    case "$condition" in
        main) config=main ;;
        outcome_only) config=outcome ;;
        naive_shaped) config=naive ;;
        base_rl) config=base_rl; model=Qwen/Qwen2.5-1.5B ;;
        *) exit 2 ;;
    esac
    for seed in 42 102 202; do
        dir="outputs/$condition/seed_$seed"
        python scripts/train_grpo.py --config "configs/grpo_$config.yaml" --seed "$seed"
        python scripts/eval_checkpoint.py --model "$model" --adapter "$dir/final" --output "$dir" --compare outputs/sft
        if [ -d "$dir/best" ]; then
            python scripts/eval_checkpoint.py --model "$model" --adapter "$dir/best" --output "$dir/eval_best" --compare outputs/sft
        fi
    done
done
