SLUG: `cola`

# SELECTION: which CoLA experiment is migrated to the TPU

Paper: *CoLA: Compute-Efficient Pre-Training of LLMs via Low-Rank Activation* (Liu et al., EMNLP 2025, arXiv:2502.10940).
Code: https://github.com/alvin-zyl/CoLA @ `d2999e9b435c1bff9a1fb1dfdf820ac0b958cd1e` (commit 1 of this repository).

**Headline claim.** Replacing every linear layer of a LLaMA model with a low-rank auto-encoder `B σ(A x)` halves pre-training compute while keeping full-rank validation perplexity on C4 (Table 4: 60M CoLA 34.04 vs. full-rank 34.06; 130M 24.48 vs. 24.36; 350M 19.40 vs. 18.80; 1B 15.52 vs. 15.56).

## Candidates

All runs pre-train on C4 (`allenai/c4`, English, streamed from the Hugging Face Hub, public, no registration) with the T5 tokenizer (`t5-base`, public), AdamW in BF16, 512 sequences × 256 tokens per optimizer step. Time estimates: compute ≈ 6 × (non-embedding + lm_head parameters) × tokens; for the 60M model this is ≈ 2.1e17 FLOP, i.e. about 1.5–3 h on one L4 and of the same order on one v5e chip (197 bf16 TFLOP/s peak); the GPU smoke run gives the measured number (below).

| Candidate | Paper number | Steps / tokens | Est. time on 1 chip | Fits v5e-1 (16 GB)? | Script in repo |
|---|---|---|---|---|---|
| **CoLA-60M, C4** | Table 4: PPL 34.04 | 10k / 1.3B | ~1.5–3 h | yes (43M params; activations handled by the per-device micro-batch, see below) | `scripts/cola_scripts/cola60m.sh`, `cola_configs/cola_60m.json` |
| CoLA-M-60M, C4 | not reported separately at 60M (Table 4 lists CoLA) | 10k / 1.3B | ~2–3.5 h (recomputation) | yes | `scripts/cola_m_scripts/colam60m.sh` |
| CoLA-130M, C4 | Table 4: PPL 24.48 | 20k / 2.6B | ~8–12 h | yes | `cola130m.sh` |
| CoLA-350M, C4 | Table 4: PPL 19.40 | 60k / 7.9B | days | memory yes, time no | `cola350m.sh` |
| CoLA-1B / 7B, C4 | Tables 4, 5 | 100k / 150k | weeks | no | `cola1b.sh`, `cola7b.sh` |
| Full-rank LLaMA-60M baseline | Table 4: PPL 34.06 | 10k | ~2–3 h | yes | no config/script shipped (`--model_type llama` needs a LLaMA config the repo does not have) |
| BERT-Large GLUE fine-tuning | Table 7 | — | — | — | not in the repository |

## Choice: CoLA-60M pre-training on C4 (Table 4, PPL 34.04)

It is the only configuration that directly supports the headline claim (CoLA matches full-rank perplexity at half the compute; Table 4 and Table 6), has its own script and config in the repository, and fits both the 16 GB chip and the ~4 h budget. The larger CoLA models are the same code path at 2× to 100× the cost; CoLA-M-60M has no separately reported 60M number. All data and the tokenizer are public, so no permission is needed.

### Exact command (from `scripts/cola_scripts/cola60m.sh`, defaults)

```bash
torchrun --standalone --nproc-per-node=1 --master-port=$PORT main.py \
    --model_type cola --model_config cola_configs/cola_60m.json \
    --lr 0.006 --optimizer adamw --batch_size $BZ --total_batch_size 512 \
    --num_training_steps 10000 --warmup_steps 2000 --weight_decay 0.01 \
    --dtype bfloat16 --eval_every 1000 --grad_clipping 0.5 --run_name cola_60m-LR-0.006
```

Hyperparameters: model `cola_60m.json` (d=512, 8 layers, 8 heads, rank 128, vocab 32000), AdamW, peak LR 0.006, cosine schedule to 0.1× with 2,000 warm-up steps, weight decay 0.01, gradient clipping 0.5, global batch 512 sequences of 256 tokens, 10,000 optimizer steps, BF16 model and optimizer states, seed 42 (default), C4 train stream shuffled with seed 42, evaluation every 1,000 steps and after training on the first ~10M tokens of the C4 validation stream (shuffled with seed 42), checkpoint at step 10,000 and at the end.

**Per-device micro-batch (`BZ`).** The script's default is `BZ=256` (the paper used 40/80 GB A100s), and the README says that BZ is the per-GPU batch and that "gradient accumulation makes up the rest of the 512 sequences" (it uses 64, 32 and 16 for larger models). On the 24 GB L4 `BZ=256` and `BZ=128` run out of memory in the first forward pass ([E8]: the float32 cross-entropy over 32,000-way logits), so the GPU reference runs use **`BZ=64` with 8 accumulation steps (global batch 512, unchanged)**. The TPU runs use the same `--batch_size 64`, so that both platforms do exactly the same accumulation.

Environment notes (no code change): the repository ships no requirements file; both VMs use the same era-matched pins (`transformers==4.47.1`, `datasets==3.2.0`, `tokenizers==0.21.0`, `wandb==0.19.1`, `loguru==0.7.3`, `bitsandbytes==0.45.0`, `tqdm==4.67.1`, `sentencepiece==0.2.0`), with torch 2.5.1+cu124 on the GPU and torch 2.15.0 + torch_tpu 0.3.0 on the TPU. `WANDB_MODE=offline` is set because there is no W&B account; the per-step metrics are read back from the offline W&B run file.

**Run-time caps for smoke runs** (both platforms): `--num_training_steps 60 --eval_every 50 --save_every 50` (60 optimizer steps; one in-loop evaluation and checkpoint at step 50; the final checkpoint and final evaluation after training). Everything else as above. (The training loop stops when `update_step > num_training_steps`, so the code performs `num_training_steps + 1` optimizer steps; this is identical on both platforms.)

## Consistency criteria (fixed before the first TPU run)

Reference: one GPU full run of the original code (L4, `BZ=64`, seed 42). TPU: the full attempt with the same command and seed. The primary metric is the paper's metric, **validation perplexity on C4 after training** (`Eval loss and perplexity at step ...` of the final evaluation).

Justification of the thresholds from the paper:
- Table 4 (60M): CoLA 34.04, full-rank 34.06, SLTrain 34.15, GaLore 34.88, ReLoRA 37.04. The paper calls 34.04 vs. 34.06 "on par" and claims CoLA beats GaLore (+0.84) and ReLoRA (+3.00). Table 6: the compute-matched full-rank "Control" is 37.73 (+3.69); Table 11: the ablations at 60M differ by +0.31 to +2.22.
- A hardware port of a BF16 training run (BF16 weights *and* optimizer states, LR 0.006) is expected to change the result by about as much as a different seed, i.e. by a few tenths of a perplexity point; the threshold must be loose enough for that and tight enough to catch a port that changes the paper's conclusion. **0.8 PPL** is just below the smallest gap in Table 4 that the paper presents as a real difference between methods (CoLA vs. GaLore, 0.84) and far below the gaps to ReLoRA, Control and the ablations; a TPU result within 0.8 of the GPU result therefore keeps CoLA in the same place relative to every baseline of Table 4 except the "on par" ones.

**Full-run criteria (all must hold):**

| ID | Metric | Threshold | Source |
|---|---|---|---|
| F1 | Final validation perplexity (final evaluation after training) | \|PPL_TPU − PPL_GPU\| ≤ 0.8 | Table 4 (gap CoLA–GaLore 0.84) |
| F2 | Validation loss at each of the 10 in-training evaluations (steps 1000, …, 10000) | max \|Δ loss\| ≤ 0.10 nats | same curve must be followed during training (0.10 nats ≈ 10 % PPL early, where the curves are steep) |
| F3 | Training loss, mean over the last 500 optimizer steps | \|Δ\| ≤ 0.05 nats | ln(34.88/34.04) = 0.024 per Table 4 gap; 0.05 allows step-level noise of a 500-step mean |
| F4 | Run integrity | same number of optimizer steps and evaluations as the GPU run, no NaN/Inf loss, final checkpoint written | Part A.1/A.2 |

**Smoke check (looser; TPU smoke attempt vs. GPU smoke run, same caps and seed):**

| ID | Metric | Threshold |
|---|---|---|
| S1 | Completion | exit code 0; 61 optimizer steps; evaluation at step 50 and final evaluation; checkpoints at step 50 and at the end |
| S2 | Training loss of the first optimizer step (same initial weights from the CPU RNG with seed 42, same first batch) | \|Δ\| ≤ 0.05 nats |
| S3 | Training loss, mean over the last 10 optimizer steps | \|Δ\| ≤ 0.15 nats |
| S4 | Validation loss of the final evaluation | \|Δ\| ≤ 0.15 nats |
| S5 | No NaN/Inf in any logged loss | — |

The thresholds will not be changed after TPU results are seen; any change goes through the user first and is recorded in MIGRATION_LOG.md.
