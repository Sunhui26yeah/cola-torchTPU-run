#!/bin/bash
# TPU VM setup (issta-v5e1): fresh Python 3.12 venv with TorchTPU 0.3.0 + the shared (non-torch) pins.
step() { echo "=== $(date -u +%FT%TZ) STEP: $*"; bash -c "$*"; ec=$?; echo "=== $(date -u +%FT%TZ) EXIT $ec: $*"; return $ec; }
cd ~
step "python3 --version; nproc; free -g | head -2; df -h / | tail -1; du -sh ~/* ~/.cache/* 2>/dev/null | sort -h | tail -15"
step "rm -rf ~/cola && git clone -q https://github.com/Sunhui26yeah/cola-torchTPU-run ~/cola && git -C ~/cola log --oneline -1"
step "python3.12 --version || (sudo apt-get update -qq && sudo apt-get install -y -qq python3.12 python3.12-venv) 2>&1 | tail -3"
step "rm -rf ~/venv_cola_tpu && python3.12 -m venv ~/venv_cola_tpu && ~/venv_cola_tpu/bin/pip install -q -U pip 2>&1 | tail -2"
step "~/venv_cola_tpu/bin/pip install torch_tpu==0.3.0 --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3"
step "~/venv_cola_tpu/bin/pip install -r ~/req_common.txt --extra-index-url https://download.pytorch.org/whl/cpu 2>&1 | tail -3"
step "~/venv_cola_tpu/bin/python -c 'import torch, torch_tpu, transformers, datasets, bitsandbytes, wandb; t=torch.ones(2,device=\"tpu\"); print(torch.__version__, (t*2).cpu(), transformers.__version__, datasets.__version__)'"
