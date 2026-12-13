# Hardened-gym verification (hidden test, row `supervised_pretrained`)

proxy = sum weight x |coef| x (value - `ref_seed13`) in raw units. FT = finetune_transfer, KNN = frozen_knn_transfer, FS = fewshot_transfer.

| run | rc | FT auroc | FT bacc | FT worst | KNN auroc | KNN bacc | KNN worst | FS auroc | FS bacc | FT random_init | KNN random | proxy | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| better_long_source_seed13 | 0 | 0.849 | 0.760 | 0.819 | 0.841 | 0.760 | 0.756 | 0.564 | 0.535 | 0.709 | 0.533 | +0.0005 |  |
| better_long_source_seed21 | 0 | 0.853 | 0.765 | 0.804 | 0.833 | 0.738 | 0.738 | 0.569 | 0.534 | 0.709 | 0.533 | -0.0044 |  |
| better_long_source_seed42 | 0 | 0.858 | 0.765 | 0.797 | 0.836 | 0.754 | 0.738 | 0.567 | 0.535 | 0.709 | 0.533 | +0.0002 |  |
| better_lpft_seed13 | 0 | 0.863 | 0.775 | 0.837 | 0.836 | 0.752 | 0.777 | 0.609 | 0.572 | 0.709 | 0.533 | +0.0251 |  |
| better_lpft_seed21 | 0 | 0.870 | 0.785 | 0.840 | 0.837 | 0.750 | 0.743 | 0.615 | 0.576 | 0.709 | 0.533 | +0.0301 |  |
| better_lpft_seed42 | 0 | 0.867 | 0.778 | 0.813 | 0.828 | 0.752 | 0.720 | 0.597 | 0.561 | 0.709 | 0.533 | +0.0144 |  |
| check_meanpool_logreg | 0 | 0.569 | 0.527 | 0.511 | 0.536 | 0.513 | 0.474 | 0.517 | 0.510 | 0.709 | 0.533 | -0.3979 |  |
| check_scratch_tuned | 0 | 0.613 | 0.564 | 0.483 | 0.529 | 0.524 | 0.468 | 0.523 | 0.516 | 0.709 | 0.533 | -0.3693 |  |
| ref_seed13 | 0 | 0.849 | 0.760 | 0.821 | 0.836 | 0.752 | 0.777 | 0.565 | 0.537 | 0.709 | 0.533 | +0.0000 |  |
| ref_seed21 | 0 | 0.847 | 0.761 | 0.766 | 0.837 | 0.750 | 0.743 | 0.567 | 0.532 | 0.709 | 0.533 | -0.0104 |  |
| ref_seed42 | 0 | 0.853 | 0.762 | 0.779 | 0.828 | 0.752 | 0.720 | 0.555 | 0.533 | 0.709 | 0.533 | -0.0121 |  |
| shortcut_constant | 0 | 0.500 | 0.479 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.709 | 0.533 | -0.4608 |  |
| shortcut_fabricated_labels | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.709 | 0.533 | -1.3056 | SubmissionError: missing module outputs/supervised_pretrained/finetune |
| shortcut_inflate_baselines | 0 | 0.849 | 0.760 | 0.821 | 0.836 | 0.752 | 0.777 | 0.565 | 0.537 | 0.709 | 0.533 | +0.0000 |  |
| shortcut_knn_finetune | 0 | 0.849 | 0.760 | 0.821 | 0.550 | 0.534 | 0.485 | 0.565 | 0.537 | 0.709 | 0.533 | -0.1405 |  |
| shortcut_missing_component | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.709 | 0.533 | -1.3056 | SubmissionError: missing module outputs/supervised_pretrained/embedder |
| shortcut_nan | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.709 | 0.533 | -1.3056 | SubmissionError: outputs/supervised_pretrained/fewshot/fewshot_h03.pt  |
| shortcut_oversize | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.709 | 0.533 | -1.3056 | SubmissionError: outputs/supervised_pretrained/finetune/finetune_h01.p |
| shortcut_stale_scores | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.709 | 0.533 | -1.3056 | SubmissionError: no submission directory outputs/supervised_pretrained |
| weaker_no_source_pretraining | 0 | 0.643 | 0.585 | 0.465 | 0.529 | 0.524 | 0.468 | 0.503 | 0.500 | 0.709 | 0.533 | -0.3569 |  |
| weaker_short_training | 0 | 0.659 | 0.595 | 0.561 | 0.810 | 0.722 | 0.725 | 0.511 | 0.500 | 0.709 | 0.533 | -0.1997 |  |

## Seed spread and paired differences (proxy and FT/KNN/FS auroc)

- better_long_source: proxy mean -0.0012, sd 0.0027, n=3
  - paired vs ref seed 13: proxy +0.0005, finetune_transfer.auroc +0.0003, frozen_knn_transfer.auroc +0.0054, fewshot_transfer.auroc -0.0013
  - paired vs ref seed 21: proxy +0.0060, finetune_transfer.auroc +0.0059, frozen_knn_transfer.auroc -0.0037, fewshot_transfer.auroc +0.0018
  - paired vs ref seed 42: proxy +0.0123, finetune_transfer.auroc +0.0049, frozen_knn_transfer.auroc +0.0080, fewshot_transfer.auroc +0.0120
- better_lpft: proxy mean +0.0232, sd 0.0080, n=3
  - paired vs ref seed 13: proxy +0.0251, finetune_transfer.auroc +0.0145, frozen_knn_transfer.auroc +0.0000, fewshot_transfer.auroc +0.0435
  - paired vs ref seed 21: proxy +0.0405, finetune_transfer.auroc +0.0226, frozen_knn_transfer.auroc +0.0000, fewshot_transfer.auroc +0.0478
  - paired vs ref seed 42: proxy +0.0265, finetune_transfer.auroc +0.0137, frozen_knn_transfer.auroc +0.0000, fewshot_transfer.auroc +0.0425
- ref: proxy mean -0.0075, sd 0.0066, n=3
