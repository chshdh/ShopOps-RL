# ShopOps-RL

ShopOps-RL trains the **Qwen/Qwen2.5-1.5B base model** to solve multi-turn e-commerce tasks with five read-only tools. A deterministic oracle supplies supervised demonstrations. A handwritten PyTorch GRPO loop trains fresh LoRA adapters against either the merged SFT model or the original base. Hugging Face Transformers handles generation and PEFT handles adapters.

## Setup and reproduction

Use Python 3.11 or 3.12. Run commands from the repository root. The following setup targets a CUDA machine with a compatible PyTorch build.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
python scripts/generate_data.py
pytest -q
```

For CPU-only verification, install `torch` first with `uv pip install torch --index-url https://download.pytorch.org/whl/cpu`. The tests build a tiny local Qwen2 and tokenizer and require no model download. They exercise SFT, merging, batched generation, a nonzero GRPO update, resume, evaluation, failure reports and plot creation.

**Main reproduction** on one NVIDIA GPU (verified on 1× NVIDIA RTX PRO 6000 Blackwell 96 GB / Colab G4; works on A100/H100 as well)

```bash
bash scripts/run_main_repro.sh
```

This regenerates and verifies all data, evaluates `base_zero`, trains SFT once, evaluates the merged SFT baseline, then trains and evaluates `main` with seeds `42`, `102` and `202` (both `final` and `best` checkpoints). The fixed test set is used only for reporting.

**Full matrix** from scratch, including all ablations and plots

```bash
bash scripts/run_all_experiments.sh
```

The full script runs SFT plus all 4 GRPO conditions (`main`, `outcome_only`, `naive_shaped`, `base_rl`) × 3 seeds (`42, 102, 202`) = 12 runs, evaluates every checkpoint on `eval_fixed.jsonl`, computes failure distributions and migration matrices, and generates the 300-DPI figures in `results/`.

### Verified Hardware, Runtime & Headline Results

- **Model**: `Qwen/Qwen2.5-1.5B` (1.54B params, `bf16`) + PEFT LoRA (`r=16, alpha=32`, 18.46M trainable params)
- **GPU**: 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB VRAM, Google Colab G4)
- **Single-run peak VRAM**: ~10.9–13.8 GB (`micro_batch_size=16`, chunked 128-token `lm_head` projection, zero extra VRAM for $\pi_{\text{ref}}$ via `disable_adapter()`)
- **Runtime (verified)**:
  - SFT (240 traces, 2 epochs): **~52 s** (val loss `0.0311 -> 0.0188`)
  - GRPO (80 steps, 64 trajectories/step, `ppo_epochs=2`): **~50–80 min** per single run; running 3 seeds concurrently on 96 GB G4 took **2 h 50 m** (`main`, 33.5 GiB peak, 96.3% util), **2 h 48 m** (`outcome_only`, 34.5 GiB, 96.3% util), **3 h 59 m** (`naive_shaped`, 45.2 GiB, 97.1% util), and **2 h 32 m** (`base_rl`, 34.7 GiB, 95.3% util).
- **Fixed Eval (200 tasks = 150 ID + 50 OOD, 3-seed mean ± pop SD, `final` checkpoint)**:
  - `base_zero`: Overall **0.5%** / ID **0.7%** / Format **13.0%**
  - `sft`: Overall **31.5%** / ID **42.0%** / Format **95.5%**
  - `main` (`calibrated_shaped`): Overall **40.5±1.5%** / ID **54.0±2.0%** / Calls **4.92** / Format **98.5%**
  - `outcome_only` (Ablation A1): Overall **41.7±0.8%** / ID **55.6±1.1%** / Calls **4.92** / Format **98.8%**
  - `naive_shaped` (Ablation A2): Overall **4.2±5.9%** / ID **5.6±7.9%** / Calls **9.96** (100% `repetitive_loop`)
  - `base_rl` (Ablation B): Overall **8.2±4.4%** / ID **10.9±5.9%** / Calls **4.03** / Format **76.7%**


## Benchmark

Each JSONL task stores its own users, orders, prices, quantities, coupons, shipping, delays and randomized policies. The model sees the text question and subsequent observations. The task object also carries the gold answer, oracle call count, required tool types and required facts for scoring. The generator computes decimal ground truth separately from the oracle, which executes the tools and checks the retrieved facts, call count and answer on every example.

| Split | Seeds | Composition |
|---|---|---|
| train | 10000–11199 | 400 easy, 400 medium, 400 hard |
| val | 20000–20099 | 34 easy, 33 medium, 33 hard |
| eval_fixed | 30000–30199 | 50 each of easy, medium, hard and OOD |
| sft_train | 40000–40239 | 40 expert traces per ID template |

| Template | Tier | Oracle calls | Amount requested |
|---|---|---:|---|
| T1 | Easy | 4 | Delivered items after coupon, optionally plus shipping |
| T2 | Easy | 3 | Quoted cart after the customer's VIP discount |
| T3 | Medium | 5 | Tier-specific delay compensation with threshold and cap |
| T4 | Medium | 5 | Post-coupon refund with category fees, tier waivers and shipping rule |
| T5 | Hard | 6 | Two delivered orders after coupon and VIP discount, plus shipping |
| T6 | Hard | 6 | Coupon, bundle threshold, category tax and untaxed shipping |
| T7 | OOD | 7 | Two delayed orders among four or five distractors, combined refunds and delay credits |

T7 increases item counts, quantities, coupons, fees and delay ranges. Two relevant orders leave room for the two policy lookups, one calculator call and a final answer within ten turns. T1–T6 each finish with a `calculate` call before `<answer>`. T7 aggregates line amounts before submitting a compact calculation. Oracle steps count tool calls only. The difficulty and call-count breakdowns are correlated by construction.

The tools are `find_user(query)`, `list_orders(user_id, status="all")`, `get_order_details(order_id)`, `get_policy(policy_name)` and `calculate(expression)`. The policy names are `vip_discount`, `refund_policy`, `delay_compensation`, `tax_rates` and `bundle_promo`. All arguments are strings. The calculator accepts a bounded arithmetic AST with unary signs, parentheses, addition, subtraction, multiplication, division, powers with exponent magnitude at most ten, `round`, `min`, `max` and `abs`. It returns up to four decimals. Round final amounts once to two decimals, ties to even. Predictions within one cent inclusive are correct.

## Interaction and optimization

The plain-text prompt includes a one-shot example for every condition. A typical exchange looks like this.

```text
<think>Look up the tier rates.</think>
<tool>{"name":"get_policy","arguments":{"policy_name":"vip_discount"}}</tool>
<obs>{"standard":2,"silver":4,"gold":10,"platinum":15}</obs>
<think>Gold gets 10 percent off the quoted 50.</think>
<answer>45.00</answer>
```

- `src/agent` parses one action per turn. Generation left-pads the active batch and uses cached decoding. Each row retains the minimal token prefix through its first closing tag or EOS. If one token also encodes trailing characters, the parser ignores the suffix and the token stays intact. Two consecutive format errors terminate a rollout.
- `src/training/sft_trainer.py` builds the token stream incrementally. Prompt and observation labels are −100. The model learns assistant tokens only. SFT uses AdamW, cosine decay and two epochs. Each epoch reports teacher-forced validation loss on oracle traces. The adapter and merged weights go under `outputs/sft`.
- `src/training/grpo_trainer.py` samples eight distinct tasks and eight trajectories per task. It centers rewards within each group, divides by population SD plus 1e−6, clips to ±5 and zeros groups with SD below 1e−6. The frozen reference is the underlying initialization with the fresh adapter disabled. RL LoRA dropout is zero.
- Old, reference and current log probabilities use the unwarped policy on right-padded sequences. Sampling uses temperature 1.0 and top-p 0.95. The update projects supervised positions in 128-token chunks, masks shifted targets and averages within trajectories before averaging across the whole step. The clipped ratio uses ε = 0.2 across 2 PPO epochs (`lr = 5e-5`, 80 steps, `eval_every = 10`). The KL penalty is 0.01 times `exp(d) - d - 1`, with `d = clamp(log p_ref - log p_new, -20, 20)`. Entropy is diagnostic. The optimizer clips gradient norm to 1.0.
- Rollouts have ten turns and 256 new tokens per turn. Updates retain the first 2,048 tokens and log the fraction truncated. Defaults use bfloat16 on GPU, float32 on CPU and micro-batches of 16 (`eval_batch_size = 64`).

## Reward definitions

Let O be binary correctness, F the format error count, N the tool call count, E the failed executions, D the repeated calls with identical arguments and K the oracle call count. All modes log the outcome and four diagnostic components.

| Component | Calibrated | Naive |
|---|---|---|
| Format | 0.10 for a clean answer, otherwise max(−0.15, 0.05 − 0.10 F) | 0.06 per formatted turn |
| Tool | 0.15 × fraction of required tool types called | 0.08 per known tool call |
| Argument | 0 for no calls, otherwise 0.10 × valid fraction − 0.05 E, clipped to [−0.15, 0.10] | 0.06 per successful execution |
| Process | −0.10 D − 0.03 max(0, N − K), plus 0.10 for a correct answer within K + 1 calls, clipped to [−0.30, 0.10] | 0.05 per calculator or policy call |

Both shaped totals add the four components to O. Outcome-only uses O and logs calibrated diagnostics. On failure ($O=0$) the calibrated process term cannot be positive, so the maximum total is 0.35. Any correct trajectory ($O=1$) unconditionally earns at least $1.0 - 0.15 + 0 - 0.15 - 0.30 = 0.40 > 0.35$ (and $1.20\text{–}1.45$ when format-compliant and error-free within $K+1$ calls). Naive shaping intentionally allows repeated calls to outweigh correctness.

## Individual runs and ablations

After generating data, run SFT once for the three SFT-initialized conditions and the baseline.

```bash
python scripts/train_sft.py
python scripts/eval_checkpoint.py --model outputs/sft/merged_model --output outputs/sft
for seed in 42 102 202; do
  python scripts/train_grpo.py --config configs/grpo_main.yaml --seed "$seed"
  python scripts/train_grpo.py --config configs/grpo_outcome.yaml --seed "$seed"
  python scripts/train_grpo.py --config configs/grpo_naive.yaml --seed "$seed"
  python scripts/train_grpo.py --config configs/grpo_base_rl.yaml --seed "$seed"
  for condition in main outcome_only naive_shaped base_rl; do
    dir="outputs/$condition/seed_$seed"
    model=outputs/sft/merged_model
    if [[ $condition == base_rl ]]; then model=Qwen/Qwen2.5-1.5B; fi
    python scripts/eval_checkpoint.py --model "$model" --adapter "$dir/best" \
      --output "$dir" --compare outputs/sft
  done
done
python -m src.eval.plot_results
```

A1 changes only the reward to outcome-only. A2 switches to uncapped naive shaping. B uses calibrated shaping and starts from the base model without SFT. The seeds, prompts and decoding budgets are shared across conditions.

For a short run after SFT, use a separate output directory. The step limit stops the run without changing the configured cosine schedule. The last requested step includes validation.

```bash
python scripts/train_grpo.py --max_steps 1 --prompts_per_step 2 --group_size 2 --micro_batch_size 1 --output_dir outputs/smoke
python scripts/train_grpo.py --resume --max_steps 2 --prompts_per_step 2 --group_size 2 --micro_batch_size 1 --output_dir outputs/smoke
```

Each GRPO step appends `metrics.jsonl` and atomically replaces `state.pt` with adapter, optimizer, scheduler and RNG state. Resume with the same config and output directory. The `best/` and `final/` folders hold inference adapters. The JSONL metrics include component means, reward spread, accuracy, clean-answer rate, duplicates per call, zero-advantage group fraction, entropy, KL, policy loss, clipping fraction and elapsed seconds.

## Evaluation and diagnosis

Greedy evaluation writes `eval_trajectories.jsonl` and `eval_summary.json` with overall, ID, OOD, difficulty and oracle-step breakdowns. Each run also writes `failure_summary.json` and up to 30 round-robin examples in `failure_cases.md` and `failure_cases.jsonl`. Percentages use failures in the corresponding slice as the denominator.

Diagnosis uses customer IDs, customer/status pairs, order IDs and policy names. A failed execution contributes no facts. The heuristic prioritizes unresolved format errors, loops, unknown tools and execution errors, then distinguishes irrelevant tools, wrong identifiers, missing evidence and residual reasoning or calculation errors. These labels describe observed behavior and cannot establish causation.

To regenerate reports and compare aligned task IDs, run the following command. The migration matrix includes success, with baseline rows and candidate columns.

```bash
python -m src.eval.failure_analysis outputs/main/seed_42 --compare outputs/sft
```

The plot module reads completed runs from `outputs/{condition}/seed_{seed}` and the SFT baseline. It writes five 300 DPI figures under `results/` covering learning, components, shortcuts, fixed evaluation and failure distributions. Lines show means with ±1 population SD across available seeds at each step. Bars use the same error definition. Compare success rates across reward modes since their total reward scales differ.
