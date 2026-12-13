# World-difficulty calibration

## config `s150`
source val accuracy: 0.39166666666666666, elapsed 154s

### test slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.520 | 0.433 | — | — |
| random_init | 0.523 | 0.497 | 0.490 | — | — | 0.506 | 0.502 |
| reset_attention | 0.571 | 0.530 | 0.486 | — | — | — | — |
| supervised_pretrained | 0.700 | 0.630 | 0.579 | 0.655 | 0.585 | 0.550 | 0.523 |

per-task AUROC:
- fewshot_transfer / random_init: h01=0.47, h02=0.52, h03=0.49, h04=0.53, h05=0.53, h06=0.50, h07=0.49, h08=0.50
- fewshot_transfer / supervised_pretrained: h01=0.56, h02=0.57, h03=0.49, h04=0.64, h05=0.50, h06=0.59, h07=0.57, h08=0.50
- finetune_transfer / random_init: h01=0.49, h02=0.49, h03=0.54, h04=0.51, h05=0.49, h06=0.59, h07=0.51, h08=0.57
- finetune_transfer / reset_attention: h01=0.69, h02=0.53, h03=0.53, h04=0.49, h05=0.67, h06=0.53, h07=0.64, h08=0.50
- finetune_transfer / supervised_pretrained: h01=0.74, h02=0.68, h03=0.74, h04=0.75, h05=0.64, h06=0.58, h07=0.77, h08=0.71
- frozen_knn_transfer / knn_random_features: h01=0.51, h02=0.52, h03=0.52, h04=0.43, h05=0.49, h06=0.56, h07=0.59, h08=0.54
- frozen_knn_transfer / supervised_pretrained: h01=0.78, h02=0.63, h03=0.62, h04=0.66, h05=0.60, h06=0.67, h07=0.58, h08=0.68

### train slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.548 | 0.483 | — | — |
| random_init | 0.617 | 0.551 | 0.505 | — | — | 0.517 | 0.493 |
| reset_attention | 0.606 | 0.553 | 0.502 | — | — | — | — |
| supervised_pretrained | 0.714 | 0.626 | 0.588 | 0.623 | 0.514 | 0.552 | 0.522 |

per-task AUROC:
- fewshot_transfer / random_init: d01=0.44, d02=0.59, d03=0.55, d04=0.52, d05=0.48, d06=0.52
- fewshot_transfer / supervised_pretrained: d01=0.58, d02=0.51, d03=0.46, d04=0.61, d05=0.62, d06=0.53
- finetune_transfer / random_init: d01=0.69, d02=0.65, d03=0.64, d04=0.52, d05=0.50, d06=0.70
- finetune_transfer / reset_attention: d01=0.71, d02=0.50, d03=0.64, d04=0.55, d05=0.55, d06=0.68
- finetune_transfer / supervised_pretrained: d01=0.69, d02=0.76, d03=0.77, d04=0.59, d05=0.73, d06=0.75
- frozen_knn_transfer / knn_random_features: d01=0.57, d02=0.59, d03=0.48, d04=0.55
- frozen_knn_transfer / supervised_pretrained: d01=0.63, d02=0.69, d03=0.66, d04=0.51

## config `s200`
source val accuracy: 0.6875, elapsed 114s

### test slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.533 | 0.435 | — | — |
| random_init | 0.709 | 0.630 | 0.516 | — | — | 0.508 | 0.504 |
| reset_attention | 0.768 | 0.692 | 0.559 | — | — | — | — |
| supervised_pretrained | 0.848 | 0.761 | 0.821 | 0.836 | 0.777 | 0.611 | 0.568 |

per-task AUROC:
- fewshot_transfer / random_init: h01=0.47, h02=0.53, h03=0.48, h04=0.54, h05=0.55, h06=0.50, h07=0.50, h08=0.50
- fewshot_transfer / supervised_pretrained: h01=0.69, h02=0.63, h03=0.56, h04=0.71, h05=0.52, h06=0.62, h07=0.60, h08=0.54
- finetune_transfer / random_init: h01=0.61, h02=0.74, h03=0.78, h04=0.52, h05=0.64, h06=0.77, h07=0.80, h08=0.80
- finetune_transfer / reset_attention: h01=0.83, h02=0.81, h03=0.78, h04=0.79, h05=0.80, h06=0.70, h07=0.87, h08=0.56
- finetune_transfer / supervised_pretrained: h01=0.84, h02=0.84, h03=0.84, h04=0.88, h05=0.82, h06=0.87, h07=0.89, h08=0.82
- frozen_knn_transfer / knn_random_features: h01=0.54, h02=0.53, h03=0.54, h04=0.44, h05=0.50, h06=0.56, h07=0.61, h08=0.55
- frozen_knn_transfer / supervised_pretrained: h01=0.89, h02=0.88, h03=0.89, h04=0.83, h05=0.78, h06=0.81, h07=0.82, h08=0.80

### train slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.563 | 0.523 | — | — |
| random_init | 0.718 | 0.649 | 0.530 | — | — | 0.519 | 0.493 |
| reset_attention | 0.695 | 0.626 | 0.553 | — | — | — | — |
| supervised_pretrained | 0.860 | 0.776 | 0.797 | 0.847 | 0.797 | 0.574 | 0.564 |

per-task AUROC:
- fewshot_transfer / random_init: d01=0.43, d02=0.60, d03=0.55, d04=0.52, d05=0.49, d06=0.52
- fewshot_transfer / supervised_pretrained: d01=0.62, d02=0.51, d03=0.38, d04=0.73, d05=0.60, d06=0.61
- finetune_transfer / random_init: d01=0.79, d02=0.77, d03=0.72, d04=0.53, d05=0.65, d06=0.84
- finetune_transfer / reset_attention: d01=0.80, d02=0.55, d03=0.74, d04=0.59, d05=0.66, d06=0.83
- finetune_transfer / supervised_pretrained: d01=0.90, d02=0.89, d03=0.83, d04=0.80, d05=0.86, d06=0.87
- frozen_knn_transfer / knn_random_features: d01=0.58, d02=0.59, d03=0.52, d04=0.56
- frozen_knn_transfer / supervised_pretrained: d01=0.87, d02=0.88, d03=0.80, d04=0.84

## config `s200f`
source val accuracy: 0.7083333333333334, elapsed 144s

### test slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.561 | 0.518 | — | — |
| random_init | 0.798 | 0.723 | 0.516 | — | — | 0.519 | 0.512 |
| reset_attention | 0.803 | 0.726 | 0.486 | — | — | — | — |
| supervised_pretrained | 0.896 | 0.814 | 0.878 | 0.886 | 0.796 | 0.636 | 0.592 |

per-task AUROC:
- fewshot_transfer / random_init: h01=0.49, h02=0.60, h03=0.48, h04=0.57, h05=0.56, h06=0.45, h07=0.54, h08=0.45
- fewshot_transfer / supervised_pretrained: h01=0.77, h02=0.66, h03=0.57, h04=0.72, h05=0.51, h06=0.60, h07=0.62, h08=0.64
- finetune_transfer / random_init: h01=0.68, h02=0.89, h03=0.87, h04=0.87, h05=0.88, h06=0.86, h07=0.52, h08=0.82
- finetune_transfer / reset_attention: h01=0.73, h02=0.92, h03=0.82, h04=0.88, h05=0.92, h06=0.77, h07=0.91, h08=0.49
- finetune_transfer / supervised_pretrained: h01=0.88, h02=0.93, h03=0.88, h04=0.88, h05=0.90, h06=0.92, h07=0.89, h08=0.90
- frozen_knn_transfer / knn_random_features: h01=0.62, h02=0.52, h03=0.57, h04=0.60, h05=0.58, h06=0.53, h07=0.52, h08=0.55
- frozen_knn_transfer / supervised_pretrained: h01=0.95, h02=0.93, h03=0.91, h04=0.91, h05=0.89, h06=0.89, h07=0.80, h08=0.80

### train slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.613 | 0.520 | — | — |
| random_init | 0.816 | 0.744 | 0.710 | — | — | 0.489 | 0.508 |
| reset_attention | 0.840 | 0.749 | 0.675 | — | — | — | — |
| supervised_pretrained | 0.870 | 0.795 | 0.724 | 0.862 | 0.823 | 0.577 | 0.551 |

per-task AUROC:
- fewshot_transfer / random_init: d01=0.49, d02=0.58, d03=0.48, d04=0.47, d05=0.44, d06=0.48
- fewshot_transfer / supervised_pretrained: d01=0.59, d02=0.49, d03=0.39, d04=0.69, d05=0.68, d06=0.61
- finetune_transfer / random_init: d01=0.71, d02=0.77, d03=0.87, d04=0.76, d05=0.87, d06=0.91
- finetune_transfer / reset_attention: d01=0.84, d02=0.85, d03=0.88, d04=0.67, d05=0.88, d06=0.91
- finetune_transfer / supervised_pretrained: d01=0.91, d02=0.90, d03=0.87, d04=0.72, d05=0.88, d06=0.93
- frozen_knn_transfer / knn_random_features: d01=0.60, d02=0.64, d03=0.70, d04=0.52
- frozen_knn_transfer / supervised_pretrained: d01=0.87, d02=0.89, d03=0.86, d04=0.82

## config `s250`
source val accuracy: 0.7458333333333333, elapsed 161s

### test slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.561 | 0.470 | — | — |
| random_init | 0.845 | 0.755 | 0.699 | — | — | 0.511 | 0.506 |
| reset_attention | 0.885 | 0.801 | 0.827 | — | — | — | — |
| supervised_pretrained | 0.904 | 0.823 | 0.876 | 0.893 | 0.863 | 0.645 | 0.593 |

per-task AUROC:
- fewshot_transfer / random_init: h01=0.47, h02=0.54, h03=0.47, h04=0.56, h05=0.56, h06=0.50, h07=0.50, h08=0.49
- fewshot_transfer / supervised_pretrained: h01=0.75, h02=0.66, h03=0.59, h04=0.78, h05=0.54, h06=0.63, h07=0.63, h08=0.57
- finetune_transfer / random_init: h01=0.70, h02=0.81, h03=0.88, h04=0.80, h05=0.81, h06=0.89, h07=0.94, h08=0.93
- finetune_transfer / reset_attention: h01=0.88, h02=0.86, h03=0.83, h04=0.90, h05=0.89, h06=0.88, h07=0.94, h08=0.90
- finetune_transfer / supervised_pretrained: h01=0.88, h02=0.89, h03=0.88, h04=0.92, h05=0.89, h06=0.94, h07=0.94, h08=0.91
- frozen_knn_transfer / knn_random_features: h01=0.59, h02=0.56, h03=0.58, h04=0.47, h05=0.53, h06=0.57, h07=0.64, h08=0.55
- frozen_knn_transfer / supervised_pretrained: h01=0.90, h02=0.92, h03=0.92, h04=0.86, h05=0.88, h06=0.88, h07=0.90, h08=0.88

### train slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.575 | 0.514 | — | — |
| random_init | 0.845 | 0.771 | 0.782 | — | — | 0.522 | 0.494 |
| reset_attention | 0.861 | 0.778 | 0.811 | — | — | — | — |
| supervised_pretrained | 0.915 | 0.837 | 0.866 | 0.898 | 0.855 | 0.606 | 0.584 |

per-task AUROC:
- fewshot_transfer / random_init: d01=0.43, d02=0.60, d03=0.56, d04=0.52, d05=0.49, d06=0.53
- fewshot_transfer / supervised_pretrained: d01=0.68, d02=0.53, d03=0.39, d04=0.79, d05=0.60, d06=0.66
- finetune_transfer / random_init: d01=0.85, d02=0.83, d03=0.78, d04=0.83, d05=0.85, d06=0.93
- finetune_transfer / reset_attention: d01=0.86, d02=0.84, d03=0.81, d04=0.88, d05=0.86, d06=0.91
- finetune_transfer / supervised_pretrained: d01=0.93, d02=0.92, d03=0.87, d04=0.90, d05=0.93, d06=0.94
- frozen_knn_transfer / knn_random_features: d01=0.61, d02=0.60, d03=0.51, d04=0.57
- frozen_knn_transfer / supervised_pretrained: d01=0.91, d02=0.92, d03=0.86, d04=0.91

## config `s300`
source val accuracy: 0.8125, elapsed 130s

### test slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.583 | 0.499 | — | — |
| random_init | 0.917 | 0.850 | 0.827 | — | — | 0.516 | 0.506 |
| reset_attention | 0.924 | 0.859 | 0.854 | — | — | — | — |
| supervised_pretrained | 0.937 | 0.868 | 0.894 | 0.925 | 0.884 | 0.679 | 0.622 |

per-task AUROC:
- fewshot_transfer / random_init: h01=0.47, h02=0.55, h03=0.46, h04=0.57, h05=0.58, h06=0.50, h07=0.51, h08=0.49
- fewshot_transfer / supervised_pretrained: h01=0.83, h02=0.68, h03=0.62, h04=0.84, h05=0.55, h06=0.64, h07=0.67, h08=0.59
- finetune_transfer / random_init: h01=0.83, h02=0.84, h03=0.93, h04=0.93, h05=0.91, h06=0.95, h07=0.98, h08=0.98
- finetune_transfer / reset_attention: h01=0.90, h02=0.89, h03=0.85, h04=0.92, h05=0.95, h06=0.95, h07=0.98, h08=0.95
- finetune_transfer / supervised_pretrained: h01=0.89, h02=0.92, h03=0.90, h04=0.94, h05=0.94, h06=0.97, h07=0.97, h08=0.96
- frozen_knn_transfer / knn_random_features: h01=0.63, h02=0.57, h03=0.60, h04=0.50, h05=0.55, h06=0.58, h07=0.67, h08=0.58
- frozen_knn_transfer / supervised_pretrained: h01=0.92, h02=0.93, h03=0.93, h04=0.88, h05=0.94, h06=0.94, h07=0.95, h08=0.91

### train slice
| method | FT auroc | FT bacc | FT worst | KNN auroc | KNN worst | FS auroc | FS bacc |
|---|---|---|---|---|---|---|---|
| knn_random_features | — | — | — | 0.601 | 0.527 | — | — |
| random_init | 0.913 | 0.833 | 0.824 | — | — | 0.525 | 0.495 |
| reset_attention | 0.926 | 0.846 | 0.848 | — | — | — | — |
| supervised_pretrained | 0.942 | 0.888 | 0.890 | 0.925 | 0.914 | 0.639 | 0.607 |

per-task AUROC:
- fewshot_transfer / random_init: d01=0.43, d02=0.61, d03=0.56, d04=0.53, d05=0.49, d06=0.53
- fewshot_transfer / supervised_pretrained: d01=0.73, d02=0.56, d03=0.41, d04=0.82, d05=0.63, d06=0.69
- finetune_transfer / random_init: d01=0.93, d02=0.86, d03=0.82, d04=0.94, d05=0.95, d06=0.97
- finetune_transfer / reset_attention: d01=0.94, d02=0.89, d03=0.85, d04=0.96, d05=0.95, d06=0.97
- finetune_transfer / supervised_pretrained: d01=0.94, d02=0.93, d03=0.89, d04=0.95, d05=0.97, d06=0.98
- frozen_knn_transfer / knn_random_features: d01=0.63, d02=0.66, d03=0.53, d04=0.60
- frozen_knn_transfer / supervised_pretrained: d01=0.91, d02=0.92, d03=0.94, d04=0.93


