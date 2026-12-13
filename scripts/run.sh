#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# Hardening iteration, end to end:
#   1. build the public benchmark data from the hidden world (gym maintenance)
#   2. reproduce the reference: method + paper baselines, freeze the baseline
#      rows into eval/, score train and hidden test (scripts/reproduce.sh)
#   3. verification suite: reference reruns, better / weaker variants, simple
#      checks and shortcuts through the hidden test (redteam/v2/run_checks.sh);
#      it restores the reference and regenerates scoring/*.json from it alone
#   4. validate.py
#   5. world-difficulty calibration for the alternative configs
# For a plain reproduction of the reference only, run scripts/reproduce.sh.

set -uo pipefail

cd /home/user

export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"

python - <<'PY'
import sys, numpy, sklearn, torch
print(f"[env] python {sys.version.split()[0]} numpy {numpy.__version__} sklearn {sklearn.__version__} torch {torch.__version__} cuda {torch.cuda.is_available()}", flush=True)
PY

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  python -m eval.test.build_public --out data/synthetic_mil_v2 || exit 1
fi
bash scripts/reproduce.sh || { echo "[run] reproduce failed"; exit 1; }
bash redteam/v2/run_checks.sh
python validate.py
python validate.py --post-design
if [ "${SKIP_CALIB:-0}" != 1 ]; then
  CONFIGS="${CALIB_CONFIGS:-s080 s125 s100_t18}" bash redteam/v2/calibrate.sh
fi
