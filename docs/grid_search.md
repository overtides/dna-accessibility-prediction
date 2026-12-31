# Grid Search

## Overview

A grid search evaluated 12 combinations of learning rate, batch size, and convolution kernel size to identify a promising model configuration.

The search varied:

- **Learning rate:** 0.001 and 0.003
- **Batch size:** 32 and 64
- **Kernel size:** 3, 5, and 7

Each configuration was trained independently using the same chromosome-based data split. The best configuration was selected based on validation accuracy. Test-set results are reported separately.

## Experimental Setup

| Setting | Value |
|---|---|
| Number of configurations | 12 |
| Random seed | 1 |
| Maximum epochs | 20 |
| Early-stopping patience | 5 |
| Data-loader workers | 4 |
| Sequence length | 389 |
| Validation chromosomes | 11, 12, 13 |
| Test chromosomes | 8, 9, 10 |

The search used the standard four-BED-file dataset and the GRCh38 reference genome. Preprocessing produced 25,000 positive and 25,000 negative sequences.

## Validation Results

The table below compares the best validation accuracy achieved by all 12 configurations.

| Learning rate | Batch size | Kernel size | Best epoch | Validation accuracy |
|---:|---:|---:|---:|---:|
| 0.001 | 32 | 3 | 11 | 85.93% |
| 0.001 | 32 | 5 | 10 | 85.66% |
| 0.001 | 32 | 7 | 11 | 86.33% |
| 0.001 | 64 | 3 | 19 | 86.35% |
| 0.001 | 64 | 5 | 13 | 85.83% |
| 0.001 | 64 | 7 | 5 | 85.49% |
| 0.003 | 32 | 3 | 11 | **86.39%** |
| 0.003 | 32 | 5 | 13 | 86.16% |
| 0.003 | 32 | 7 | 10 | 85.91% |
| 0.003 | 64 | 3 | 10 | 86.18% |
| 0.003 | 64 | 5 | 12 | 85.95% |
| 0.003 | 64 | 7 | 10 | 86.16% |

The highest validation accuracy was achieved with a learning rate of **0.003**, batch size **32**, and kernel size **3**. Its best checkpoint occurred at epoch 11, reaching **86.39% validation accuracy**.

## Selected Configuration: Test Performance

The selected configuration was evaluated on the held-out test chromosomes. Its test accuracy, calculated from the confusion matrix, was **85.17%**.

| Metric | Result |
|---|---:|
| Test accuracy | 85.17% |
| Precision | 80.69% |
| Recall | 87.41% |
| F1-score | 83.92% |
| Specificity | 83.39% |

### Training and Validation Metrics

![Training and Validation Metrics](assets/experiments/grid_search/lr_0.003_bs_32_ks_3/lr_0.003_bs_32_ks_3_metrics.png)

The training and validation curves show how the selected model's performance changed throughout training. The validation performance provides an indication of how well the model generalizes to unseen data. The model achieved its best validation accuracy of **86.39% at epoch 11**, which was used to select the best checkpoint. Early stopping terminated training when the validation criterion no longer improved within the specified patience.

### F1-score

![F1-score](assets/experiments/grid_search/lr_0.003_bs_32_ks_3/lr_0.003_bs_32_ks_3_f1_score.png)

The F1-score curve tracks the model's validation F1-score throughout training, showing how the balance between precision and recall changes across epochs. Monitoring the F1-score helps assess whether improvements in one metric come at the expense of the other. The final test F1-score was **83.92%**, with a precision of **80.69%** and recall of **87.41%**. The higher recall indicates that the model identified a larger proportion of accessible regions, while the lower precision reflects the proportion of its accessible predictions that were actually inaccessible. Overall, the F1-score demonstrates a reasonable balance between the model's ability to identify accessible regions and limit false positive predictions.

### Confusion Matrix

![Confusion Matrix](assets/experiments/grid_search/lr_0.003_bs_32_ks_3/lr_0.003_bs_32_ks_3_confusion_matrix.png)

| | Predicted inaccessible | Predicted accessible |
|---|---:|---:|
| **Actual inaccessible** | 2,611 | 520 |
| **Actual accessible** | 313 | 2,173 |

The confusion matrix shows that the model correctly classified 2,611 inaccessible regions and 2,173 accessible regions. It misclassified 520 inaccessible regions as accessible and 313 accessible regions as inaccessible.

The model achieved higher recall (**87.41%**) than specificity (**83.39%**), suggesting that it was better at identifying accessible regions than correctly rejecting inaccessible regions. Overall, the confusion matrix corresponds to a test accuracy of **85.17%**, demonstrating the selected configuration's performance on the held-out test set.

## Interpretation

The selected configuration achieved the highest validation accuracy among the 12 tested combinations. However, the highest test accuracy was achieved by a different configuration: learning rate 0.003, batch size 64, and kernel size 3, which reached 85.54%.

Although test metrics were calculated for each configuration, model selection was based exclusively on validation accuracy. Test results are reported for performance analysis and were not used for hyperparameter selection.

## Output Files

Each configuration's output directory contains:

- `metrics.png` — training and validation metrics.
- `f1_score.png` — F1-score during training.
- `confusion_matrix.png` — test-set confusion matrix.
- `results.json` — training results and configuration information.
- `evaluation_metrics.json` — test-set evaluation metrics.

The selected configuration's graphs are stored in `docs/assets/experiments/grid_search/lr_0.003_bs_32_ks_3/`.

## Conclusion

The grid search identified a learning rate of **0.003**, batch size **32**, and kernel size **3** as the best configuration according to validation accuracy. It achieved 86.39% validation accuracy and 85.17% test accuracy, with an F1-score of 83.92%.

These results identify the strongest configuration within the tested search space, rather than establishing that it is universally optimal.