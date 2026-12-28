# CoLA: Compute-Efficient Pre-Training of LLMs via Low-Rank Activation

<p>
  <a href="https://aclanthology.org/2025.emnlp-main.230/"><img src="https://img.shields.io/badge/EMNLP%202025-Oral-1b4d90" alt="EMNLP 2025 Oral"></a>
  <a href="https://arxiv.org/abs/2502.10940"><img src="https://img.shields.io/badge/arXiv-2502.10940-b31b1b" alt="arXiv 2502.10940"></a>
  <a href="https://alvin-zyl.github.io/cola/"><img src="https://img.shields.io/badge/Project-page-2a78d6" alt="Project page"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-lightgrey" alt="Apache 2.0 license"></a>
</p>

Official code for **CoLA** and its memory-efficient implementation **CoLA-M** (EMNLP 2025, oral).

The activations of pre-trained LLMs are low-rank, yet every full-size layer computes them at full width. CoLA builds the low rank into the architecture: each linear layer becomes a small auto-encoder, `h = B σ(A x)`, with the nonlinearity inside a rank-`r` bottleneck. On LLaMA models from 60M to 7B parameters, CoLA reduces the compute cost by 2× and improves training throughput by 1.86× while keeping full-rank perplexity, and the models it produces are 2× smaller. CoLA-M keeps only the small activations for the backward pass, which cuts memory further without giving up throughput.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://alvin-zyl.github.io/cola/cola-layer-dark.png">
    <img src="https://alvin-zyl.github.io/cola/cola-layer.png" alt="A full-size layer h = σ(Wx) next to a CoLA layer h = B σ(Ax), where A maps to a rank-r bottleneck, the nonlinearity acts there, and B maps back out." width="820">
  </picture>
</p>

## Results

Validation perplexity on C4 in the compute-optimal setting, with the same setup as GaLore and SLTrain:

| | 60M | 130M | 350M | 1B |
|---|---:|---:|---:|---:|
| Full-rank | 34.06 | 24.36 | 18.80 | 15.56 |
| CoLA | **34.04** | 24.48 | 19.40 | **15.52** |
| Parameters, full-rank → CoLA | 58M → 43M | 134M → 94M | 368M → 185M | 1,339M → 609M |

More results, including LLaMA-7B, throughput and memory, are on the [project page](https://alvin-zyl.github.io/cola/) and in the [paper](https://aclanthology.org/2025.emnlp-main.230/).

## Setup

The code needs PyTorch and Hugging Face `transformers` and `datasets`, plus `wandb`, `loguru`, `bitsandbytes` and `tqdm`. The simplest way to run it is a Hugging Face Transformers Docker image with these folders mounted:

| Mount | Purpose |
|---|---|
| `/workspace` | the folder that contains this repository, e.g. mount `/user/project` if the repository is at `/user/project/CoLA` |
| `/datasets` | optional: where Hugging Face datasets are stored, if not the default cache; `--offline_mode` reads pre-tokenized C4 from `/datasets/c4/tokenized` |
| `/results` | optional: the scripts write their logs to `/results/cola/` |

Training streams the English C4 corpus (`allenai/c4`) from the Hugging Face Hub and tokenizes it with the T5 tokenizer, so no data preparation is needed.

## Pre-training

Each script starts `torchrun` on the GPUs listed in `DEVICE`. To pre-train the 1B models on four 40GB A100 GPUs:

```bash
# CoLA
DEVICE=0,1,2,3 bash scripts/cola_scripts/cola1b.sh

# CoLA-M
DEVICE=0,1,2,3 bash scripts/cola_m_scripts/colam1b.sh
```

Scripts for every model size are in `scripts/cola_scripts/` and `scripts/cola_m_scripts/`, and the model configs are in `cola_configs/`. All runs use AdamW in BF16 with 512 sequences of 256 tokens per step, weight decay 0.01 and gradient clipping 0.5.

| Model | Steps | Warm-up | Learning rate | Batch per GPU |
|---|---:|---:|---:|---:|
| 60M | 10,000 | 2,000 | 0.006 | 256 |
| 130M | 20,000 | 2,000 | 0.003 | 256 |
| 350M | 60,000 | 6,000 | 0.003 | 64 |
| 1B | 100,000 | 10,000 | 0.002 | 32 |
| 7B | 150,000 | 15,000 | 0.001 | 16 |

Gradient accumulation makes up the rest of the 512 sequences, so the batch per GPU times the number of GPUs must divide 512. Any of these can be overridden with environment variables, for example `LR=0.001 STEPS=50000 BZ=16 bash scripts/cola_scripts/cola1b.sh`; the others are `WU` (warm-up), `WD` (weight decay), `GC` (gradient clipping), `TAG` (a prefix for the run name) and `CONTINUE` (a checkpoint folder to resume from).

The scripts run in the background and write their log to `/results/cola/<run name>.log`, so create that folder first or change the path. Metrics go to Weights & Biases, and checkpoints are saved under `checkpoints/`.

## Using the model

```python
from cola import ColaConfig, ColaForCausalLM, ColaMForCausalLM

config = ColaConfig.from_pretrained("cola_configs/cola_1b.json")
model = ColaForCausalLM(config)

# CoLA-M: same architecture, saves only the low-rank activations for the backward pass
config_m = ColaConfig.from_pretrained("cola_configs/colam_1b.json")
model_m = ColaMForCausalLM(config_m)
```

The rank of every CoLA layer is set by `rank` in the config and defaults to a quarter of the hidden size. The layer itself is `cola.cola_layer.ColaLayer(in_features, out_features, rank)`.

## Citation

```bibtex
@inproceedings{liu-etal-2025-cola,
    title = "{C}o{LA}: Compute-Efficient Pre-Training of {LLM}s via Low-Rank Activation",
    author = "Liu, Ziyue  and
      Zhang, Ruijie  and
      Wang, Zhengyang  and
      Yan, Mingsong  and
      Yang, Zi  and
      Hovland, Paul D.  and
      Nicolae, Bogdan  and
      Cappello, Franck  and
      Tang, Sui  and
      Zhang, Zheng",
    editor = "Christodoulopoulos, Christos  and
      Chakraborty, Tanmoy  and
      Rose, Carolyn  and
      Peng, Violet",
    booktitle = "Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.emnlp-main.230/",
    doi = "10.18653/v1/2025.emnlp-main.230",
    pages = "4627--4645",
    ISBN = "979-8-89176-332-6"
}
```

## Acknowledgements

The model code is based on the LLaMA implementation in Hugging Face Transformers, and the pre-training setup follows GaLore.

## License

This project is released under the [Apache 2.0 license](LICENSE).
