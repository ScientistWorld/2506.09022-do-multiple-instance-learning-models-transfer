#!/bin/bash
# Redteam audit job (temporary; restored to the gym's run.sh afterwards).
set -uo pipefail
cd /home/user
export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS=1
nvidia-smi -L || true
python -c "import torch, numpy, sklearn; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
bash redteam/run_all.sh
