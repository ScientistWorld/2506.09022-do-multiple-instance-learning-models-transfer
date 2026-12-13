#!/bin/bash
# Job script (runs in the gym container, workspace at /home/user, no internet).
#
# Hardening iteration, end to end:
#   1. (CALIBRATE: SKIP_CALIB=0; done once, results in redteam/v2/calibration/)
#      world-difficulty calibration (redteam/v2/calibrate.sh) and automatic
#      choice of the difficulty (redteam/v2/select_config.py), written into
#      eval/test/world.py as ACTIVE_CONFIG
#   2. build the public benchmark data from the hidden world (gym maintenance)
#   3. reproduce the reference: method + paper baselines, freeze the baseline
#      rows into eval/, score train and hidden test (scripts/reproduce.sh)
#   4. verification suite: reference reruns, better / weaker variants, simple
#      checks and shortcuts through the hidden test (redteam/v2/run_checks.sh);
#      it restores the reference and regenerates scoring/*.json from it alone
#   5. validate.py
# For a plain reproduction of the reference only, run scripts/reproduce.sh.

set -uo pipefail

cd /home/user

export PYTHONUNBUFFERED=1
export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-1}"

python - <<'PY'
import sys, numpy, sklearn, torch
print(f"[env] python {sys.version.split()[0]} numpy {numpy.__version__} sklearn {sklearn.__version__} torch {torch.__version__} cuda {torch.cuda.is_available()}", flush=True)
PY

if [ "${SKIP_CALIB:-1}" != 1 ]; then
  bash redteam/v2/calibrate.sh
  CHOICE="$(python redteam/v2/select_config.py)" || { echo "[run] selection failed"; exit 1; }
  sed -i "s/^ACTIVE_CONFIG = .*/ACTIVE_CONFIG = \"$CHOICE\"/" eval/test/world.py
  grep -n "^ACTIVE_CONFIG" eval/test/world.py
fi
python -m eval.test.build_public --out data/synthetic_mil_v2 || exit 1
bash scripts/reproduce.sh || { echo "[run] reproduce failed"; exit 1; }
bash redteam/v2/run_checks.sh
python validate.py
python validate.py --post-design
