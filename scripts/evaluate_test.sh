#!/bin/bash
# Hidden test. Takes no arguments: scores every submission directory under
# outputs/ (plus the fixed baseline rows held in eval/test/fixed/) on hidden
# bags regenerated in memory by eval/test/, and writes scoring/scores_test.json.
# A stale scores file is removed first; a missing or failed submission is
# written with the worst value in every metric.

set -euo pipefail

cd /home/user

mkdir -p scoring
rm -f scoring/scores_test.json
python -m eval.test.evaluate --outputs-root outputs --output scoring/scores_test.json
