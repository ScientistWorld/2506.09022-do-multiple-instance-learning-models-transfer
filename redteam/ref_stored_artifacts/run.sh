#!/bin/bash
# Sanity: re-score the reference method's stored artifacts (the gym's own
# outputs/synthetic_mil) through the hidden test; must equal scoring/scores_test.json.
source /home/user/redteam/lib/common.sh
rt_begin /home/user/redteam/ref_stored_artifacts
rt_copy_ref_artifacts

rt_train_scores
rt_hidden_test
