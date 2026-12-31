# Experiments and Results

## Experiment Design

The project defines five experiment configurations to evaluate model performance under different settings and dataset conditions.

| Experiment | Purpose | Main Variation |
|---|---|---|
| Experiment 1 | Baseline | Kernel size 5, learning rate 0.001, batch size 64 |
| Experiment 2 | Kernel-size comparison | Kernel size |
| Experiment 3 | Learning-rate comparison | Learning rate |
| Experiment 4 | Batch-size comparison | Batch size |
| Experiment 5 | Cross-cell-type evaluation | Separate cross-cell-type dataset |

Experiments 1–4 use the combined dataset. Experiment 5 evaluates generalization using a separate cross-cell-type dataset.
## Experiment 1 — Baseline

Experiment 1 establishes the baseline model configuration used for comparison in the subsequent hyperparameter experiments. The baseline uses a kernel size of 5, a learning rate of 0.001, and a batch size of 64.

### Model Configuration

| Parameter | Value |
|---|---:|
| Kernel size | 5 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early-stopping patience | 5 |
| Sequence length | 389 |
| Cross-cell-type evaluation | Disabled |
| Best checkpoint epoch | 13 |
| Total epochs trained | 18 |

### Training Performance

The model's best checkpoint was selected at epoch 13, achieving a validation accuracy of 85.83% and a validation loss of 0.3153.

Training continued beyond epoch 13, but the validation loss did not improve. Early stopping was triggered at epoch 18 after five consecutive epochs without an improvement in validation loss.

The training loss continued to decrease throughout training, while validation loss became more variable after the best checkpoint. This suggests that additional training did not improve the model's generalization performance.

**Training results at the best checkpoint (epoch 13):**

| Metric | Result |
|---|---:|
| Training loss | 0.3226 |
| Training accuracy | 85.85% |
| Validation loss | 0.3153 |
| Validation accuracy | 85.83% |

### Training Graphs

The training graphs illustrate the model's learning behavior across epochs.

![Training metrics](assets/experiments/baseline/baseline_metrics.png)
- **Loss:** Training loss generally decreased throughout training. Validation loss reached its lowest value at epoch 13 (0.3153), before becoming more variable. This supports the selection of epoch 13 as the best checkpoint.
- **Accuracy:** Training accuracy increased overall, while validation accuracy fluctuated across epochs. The highest validation accuracy of 85.83% was achieved at epoch 13, corresponding to the best checkpoint.

![F1-Score](assets/experiments/baseline/baseline_f1_score.png)
- **F1-score:** The F1-score reflects the balance between precision and recall. The model achieved a test F1-score of 83.10%, indicating a good balance between identifying accessible regions and limiting false-positive predictions. This is consistent with the test precision of 80.08% and recall of 86.36%, with recall higher than precision.

### Test Set Evaluation

The best checkpoint was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Test loss | 0.3331 |
| Test accuracy | 84.46% |
| Precision | 80.08% |
| Recall | 86.36% |
| F1-score | 83.10% |
| Specificity | 82.94% |
| Matthews correlation coefficient (MCC) | 0.6892 |

The model achieved a test accuracy of 84.46% and an F1-score of 83.10%. Its recall (86.36%) was higher than its precision (80.08%), indicating that it identified a relatively high proportion of accessible regions, at the cost of additional false-positive predictions.

The MCC of 0.6892 indicates a substantial level of agreement between the model's predictions and the true labels.

### Confusion Matrix

The confusion matrix shows the model's classification performance on the test set. Rows represent the actual labels, while columns represent the predicted labels.

![Confusion Matrix](assets/experiments/baseline/baseline_confusion_matrix.png)

The model correctly classified:
- **2,597** inaccessible regions (true negatives).
- **2,147** accessible regions (true positives).

It incorrectly classified:
- **534** inaccessible regions as accessible (false positives).
- **339** accessible regions as inaccessible (false negatives).

The model identified accessible regions with a recall of 86.36%, meaning it correctly detected most accessible regions. However, its lower precision of 80.08% indicates that some regions predicted as accessible were actually inaccessible. The higher number of false positives (534) compared with false negatives (339) reflects this difference.

Overall, the confusion matrix shows that the model performed reasonably well at distinguishing accessible from inaccessible regions, with slightly more difficulty avoiding false-positive predictions.
### Results Interpretation

The baseline model achieved 84.46% test accuracy, with an F1-score of 83.10% and an MCC of 0.6892. Its recall of 86.36% was higher than its precision of 80.08%, indicating that the model was more effective at identifying accessible regions than avoiding false-positive predictions.

Early stopping selected epoch 13 as the best checkpoint, while training terminated at epoch 18 after five consecutive epochs without validation loss improvement. The increasing variability in validation loss after the best checkpoint suggests that further training did not provide a generalization benefit.

These results establish the baseline against which subsequent experiments evaluate changes to the model's hyperparameters and training configuration.

## Experiment 2 - Kernel-Size Comparison

Experiment 2 evaluates the effect of changing the convolutional kernel size while keeping the other model parameters fixed. The baseline kernel size of `5` from Experiment 1 is compared against `3` and `7`.


### Model Configuration

**Shared settings:**

- Learning rate: 0.001
- Batch size: 64
- Maximum epochs: 20
- Early-stopping patience: 5

The baseline configuration (`KERNEL-SIZE = 5`) is documented in [Experiment 1 — Baseline](#experiment-1--baseline). Its results are included below for comparison.

### Results
| Metric | Kernel Size = 3 | Kernel Size = 5 (Baseline) | Kernel Size = 7 |
|---|---:|---:|---:|
| Best validation accuracy | **86.08%** | 85.83% | 85.57% |
| Best validation loss | **0.3115** | 0.3153 | 0.3314 |
| Test accuracy | **85.05%** | 84.46% | 84.03% |
| Test loss | **0.3281** | 0.3331 | 0.3441 |
| Precision | 80.94% | 80.08% | **82.10%** |
| Recall | **86.60%** | 86.36% | 81.74% |
| F1-score | **83.68%** | 83.10% | 81.92% |
| Specificity | 83.81% | 82.94% | **85.85%** |
| MCC | **0.7004** | 0.6892 | 0.6762 |
| Best checkpoint epoch | 18 | 13 | 3 |
| Early-stopping epoch | Not triggered | 18 | 8 |
| Total epochs trained | 20 | 18 | 8 |

### Training Performance

#### Kernel Size: 3

![Training metrics](assets/experiments/kernel_3/kernel_3_metrics.png)

The model trained for all 20 epochs without triggering early stopping. Its best checkpoint was selected at epoch 18, achieving a validation accuracy of 86.08% and validation loss of 0.3115.

![F1-score](assets/experiments/kernel_3/kernel_3_f1_score.png)

This configuration achieved the highest recall (86.60%) and F1-score (83.68%) among the three kernel sizes. Its training loss generally decreased throughout training, while validation performance continued to improve late in the run.

#### Kernel Size: 5 (Baseline)

The `5` baseline training graphs are presented in Experiment 1.

The best checkpoint was selected at epoch 13, achieving a validation accuracy of 85.83% and validation loss of 0.3153. Early stopping occurred at epoch 18.

#### Kernel Size: 7

![Training metrics](assets/experiments/kernel_7/kernel_7_metrics.png)

The best checkpoint was reached at epoch 3, with early stopping at epoch 8. This configuration achieved a validation accuracy of 85.57%. Its lowest validation loss was 0.3314, reached at epoch 5.

![F1-score](assets/experiments/kernel_7/kernel_7_f1_score.png)

Training loss continued to decrease, but validation performance did not improve sufficiently to prevent early stopping. This suggests that additional training did not improve generalization for this configuration.

### Confusion Matrix

Rows represent true labels and columns represent predicted labels.

#### Kernel Size: 3

![Confusion matrix for kernel size 3](assets/experiments/kernel_3/kernel_3_confusion_matrix.png)

The model produced the fewest false negatives (333), meaning it missed fewer accessible regions than the other configurations. It also achieved the highest recall (86.60%). However, it produced 507 false positives, more than the kernel size 7 configuration.

#### Kernel Size: 5 (Baseline)

The baseline confusion matrix is presented in Experiment 1.

The baseline produced 534 false positives and 339 false negatives. Its precision (80.08%) and specificity (82.94%) were lower than those of the kernel size 7 configuration, while its recall (86.36%) was close to that of kernel size 3.

#### Kernel Size: 7

![Confusion matrix for kernel size 7](assets/experiments/kernel_7/kernel_7_confusion_matrix.png)

This configuration produced the fewest false positives (443), consistent with its highest precision and specificity. However, it also produced the most false negatives (454), corresponding to its lower recall (81.74%). This indicates that it was more conservative when predicting accessible regions.

### Confusion Matrix Values

Format: `[[TN, FP], [FN, TP]]`

| Kernel Size | Confusion Matrix |
|---|---|
| 3 | `[[2624, 507], [333, 2153]]` |
| 5 (Baseline) | `[[2597, 534], [339, 2147]]` |
| 7 | `[[2688, 443], [454, 2032]]` |

### Results Interpretation

The kernel size of **3 achieved the strongest overall performance across the evaluated test metrics**, with:

- Highest test accuracy: **85.05%**
- Highest test recall: **86.60%**
- Highest test F1-score: **83.68%**
- Highest Matthews correlation coefficient: **0.7004**
- Lowest test loss: **0.3281**

The baseline kernel size of 5 achieved slightly lower test accuracy (84.46%) and F1-score (83.10%), while maintaining a similar recall (86.36%).

The kernel size of 7 achieved the highest precision (82.10%) and specificity (85.85%), and produced the fewest false positives (443). However, its lower recall indicates that it missed more accessible regions than the other configurations.

Overall, **kernel size 3 provided the strongest balance of test performance** among the three configurations. Kernel size 7 favored specificity over recall, while kernel size 3 was more effective at identifying accessible regions. These findings are limited to the kernel sizes evaluated and do not establish a universally optimal kernel size.

## Experiment 3 - Learning-Rate Comparison

Experiment 3 evaluates the effect of changing the learning rate while keeping the other model parameters fixed. The baseline learning rate of `0.001` from Experiment 1 is compared against `0.0001` and `0.003`.

### Model Configuration

**Shared settings:**

- Kernel size: 5
- Batch size: 64
- Maximum epochs: 20
- Early-stopping patience: 5

The baseline configuration (`LR = 0.001`) is documented in [Experiment 1 — Baseline](#experiment-1--baseline). Its results are included below for comparison.

### Results

| Metric | LR = 0.0001 | LR = 0.001 (Baseline) | LR = 0.003 |
|---|---:|---:|---:|
| Best validation accuracy | 85.38% | 85.83% | **86.71%** |
| Best validation loss | 0.3278 | **0.3153** | **0.3033** |
| Test accuracy | 83.91% | 84.46% | **85.24%** |
| Test loss | 0.3481 | 0.3331 | **0.3224** |
| Precision | 79.00% | 80.08% | **82.94%** |
| Recall | **86.69%** | 86.36% | 83.91% |
| F1-score | 82.66% | 83.10% | **83.42%** |
| Specificity | 81.70% | 82.94% | **86.30%** |
| MCC | 0.6796 | 0.6892 | **0.7013** |
| Best checkpoint epoch | 19 | 13 | 11 |
| Early-stopping epoch | Not triggered | 18 | 15 |
| Total epochs trained | 20 | 18 | 15 |

### Training Performance

#### Learning Rate: 0.0001

![Training metrics](assets/experiments/lr_0001/lr_0001_metrics.png)
The model trained for all 20 epochs without triggering early stopping. Its best checkpoint was selected at epoch 19 based on validation accuracy.

![F1-score](assets/experiments/lr_0001/lr_0001_f1_score.png)
This configuration achieved the highest recall (86.69%), indicating that it identified the largest proportion of accessible regions. However, this came at the cost of lower precision and specificity.

#### Learning Rate: 0.001 (Baseline)
The `0.001` baseline training graphs are presented in Experiment 1.

The best checkpoint was selected at epoch 13, achieving a validation accuracy of 85.83% and validation loss of 0.3153. Early stopping occurred at epoch 18.

#### Learning Rate: 0.003

![Training metrics](assets/experiments/lr_003/lr_003_metrics.png)
The best checkpoint was reached at epoch 11, with early stopping at epoch 15. This configuration achieved the highest validation accuracy (86.71%) and lowest validation loss (0.3033) among the three learning rates.

![F1-score](assets/experiments/lr_003/lr_003_f1_score.png)
It also achieved the highest test F1-score (83.42%), slightly outperforming the updated baseline (83.10%). This suggests that the higher learning rate provided better overall classification performance on the test dataset.

### Confusion Matrix

Rows represent true labels and columns represent predicted labels.

#### Learning Rate: 0.0001

![Confusion matrix for learning rate 0.0001](assets/experiments/lr_0001/lr_0001_confusion_matrix.png)
The model produced the fewest false negatives (331), meaning it missed fewer accessible regions than the other configurations. However, it also produced the most false positives (573), meaning more inaccessible regions were incorrectly classified as accessible. This reflects its higher recall but lower precision and specificity.

#### Learning Rate: 0.001 (Baseline)

The baseline confusion matrix is presented in Experiment 1.

The baseline produced 534 false positives and 339 false negatives. Its precision (80.08%) and specificity (82.94%) were lower than those of the 0.003 configuration, while its recall (86.36%) was higher.

#### Learning Rate: 0.003

![Confusion matrix for learning rate 0.003](assets/experiments/lr_003/lr_003_confusion_matrix.png)
This configuration produced the fewest false positives (429), consistent with its highest precision and specificity. However, it also produced the most false negatives (400), corresponding to its lower recall.

### Confusion Matrix Values

Format: `[[TN, FP], [FN, TP]]`

| Learning Rate | Confusion Matrix |
|---|---|
| 0.0001 | `[[2558, 573], [331, 2155]]` |
| 0.001 (Baseline) | `[[2597, 534], [339, 2147]]` |
| 0.003 | `[[2702, 429], [400, 2086]]` |

### Results Interpretation

The learning rate of **0.003 achieved the strongest overall performance across the evaluated test metrics**, with:

- Highest test accuracy: **85.24%**
- Highest test precision: **82.94%**
- Highest test F1-score: **83.42%**
- Highest specificity: **86.30%**
- Highest Matthews correlation coefficient: **0.7013**
- Lowest test loss: **0.3224**

The baseline learning rate of 0.001 achieved slightly higher recall (86.36% versus 83.91%), meaning it identified a larger proportion of accessible regions. However, it also produced more false positives and had lower test accuracy, precision, F1-score, specificity, and MCC.

The learning rate of 0.0001 achieved the highest recall (86.69%), but its lower precision and specificity indicate a greater tendency to classify inaccessible regions as accessible.

Overall, **0.003 provided the strongest balance of test performance** among the three configurations. The 0.0001 learning rate achieved the highest recall (86.69%), closely followed by the 0.001 baseline (86.36%). However, the 0.003 learning rate achieved better test accuracy, precision, F1-score, specificity, and MCC. These findings are limited to the learning rates evaluated and do not establish a universally optimal learning rate.

## Experiment 4 - Batch-Size Comparison

Experiment 4 evaluates the effect of changing the batch size while keeping the other model parameters fixed. The baseline batch size of `64` from Experiment 1 is compared against `32` and `128`.

### Model Configuration

**Shared settings:**

- Learning rate: 0.001
- Kernel size: 5
- Maximum epochs: 20
- Early-stopping patience: 5

The baseline configuration (`BATCH-SIZE = 64`) is documented in [Experiment 1 — Baseline](#experiment-1--baseline). Its results are included below for comparison.

### Results
| Metric | Batch Size = 32 | Batch Size = 64 (Baseline) | Batch Size = 128 |
|---|---:|---:|---:|
| Best validation accuracy | 85.41% | **85.83%** | 85.82% |
| Best validation loss | 0.3185 | **0.3153** | 0.3224 |
| Test accuracy | 84.74% | 84.46% | **84.94%** |
| Test loss | **0.3316** | 0.3331 | 0.3376 |
| Precision | **82.49%** | 80.08% | 81.73% |
| Recall | 83.19% | **86.36%** | 84.96% |
| F1-score | 82.84% | 83.10% | **83.31%** |
| Specificity | **85.98%** | 82.94% | 84.92% |
| MCC | 0.6911 | 0.6892 | **0.6964** |
| Best checkpoint epoch | 8 | 13 | 6 |
| Early-stopping epoch | 13 | 18 | 16 |
| Total epochs trained | 13 | 18 | 16 |

### Training Performance

#### Batch Size: 32

![Training metrics](assets/experiments/batch_32/batch_32_metrics.png)

The best checkpoint was selected at epoch 8, with early stopping at epoch 13. The model achieved a validation accuracy of 85.41% and a validation loss of 0.3185. Training loss generally decreased throughout training, while training accuracy increased. However, validation performance fluctuated, with a substantial increase in validation loss at epoch 13 triggering early stopping.

![F1-score](assets/experiments/batch_32/batch_32_f1_score.png)

This configuration achieved the highest test precision (82.49%) and specificity (85.98%) among the three batch sizes. It also achieved the lowest test loss (0.3316), suggesting relatively effective classification of negative samples.

#### Batch Size: 64 (Baseline)

The `64` baseline training graphs are presented in Experiment 1.

The best checkpoint was selected at epoch 13, achieving a validation accuracy of 85.83% and validation loss of 0.3153. Early stopping occurred at epoch 18.

#### Batch Size: 128

![Training metrics](assets/experiments/batch_128/batch_128_metrics.png)

The best checkpoint was reached at epoch 6, with early stopping at epoch 16. This configuration achieved a validation accuracy of 85.82%. Its lowest validation loss was 0.3224, reached at epoch 11.

![F1-score](assets/experiments/batch_128/batch_128_f1_score.png)

Training loss continued to decrease throughout training, but validation loss increased substantially after epoch 11. Validation accuracy also fluctuated considerably during the later epochs. This suggests that additional training was not improving generalization, eventually triggering early stopping.

### Confusion Matrix

Rows represent true labels and columns represent predicted labels.

#### Batch Size: 32

![Confusion matrix for batch size 32](assets/experiments/batch_32/batch_32_confusion_matrix.png)

The model produced 439 false positives and 418 false negatives. It achieved the highest specificity (85.98%) and precision (82.49%) among the three configurations, indicating that it was more effective at correctly identifying inaccessible regions. However, its recall (83.19%) was lower than that of the baseline.

#### Batch Size: 64 (Baseline)

The baseline confusion matrix is presented in Experiment 1.

The baseline produced 534 false positives and 339 false negatives. It achieved the highest recall (86.36%), meaning it identified the largest proportion of accessible regions. However, it also produced more false positives than the other two configurations.

#### Batch Size: 128

![Confusion matrix for batch size 128](assets/experiments/batch_128/batch_128_confusion_matrix.png)

This configuration produced 472 false positives and 374 false negatives. It achieved the highest test accuracy (84.94%) and F1-score (83.31%) among the three configurations. Its recall (84.96%) was higher than that of batch size 32 but lower than the baseline.

### Confusion Matrix Values

Format: `[[TN, FP], [FN, TP]]`

| Batch Size | Confusion Matrix |
|---|---|
| 32 | `[[2692, 439], [418, 2068]]` |
| 64 (Baseline) | `[[2597, 534], [339, 2147]]` |
| 128 | `[[2659, 472], [374, 2112]]` |

### Results Interpretation

The batch size of **128 achieved the strongest overall test accuracy and F1-score**, with:

- Highest test accuracy: **84.94%**
- Highest test F1-score: **83.31%**
- Highest Matthews correlation coefficient: **0.6964**

The batch size of 32 achieved the highest precision (82.49%) and specificity (85.98%), as well as the lowest test loss (0.3316). However, it also achieved the lowest recall (83.19%) and produced more false negatives than the other configurations.

The baseline batch size of 64 achieved the highest recall (86.36%) and best validation performance, with a validation accuracy of 85.83% and validation loss of 0.3153. However, its test accuracy (84.46%) was lower than those of both alternative batch sizes.

Overall, **batch size 128 provided the strongest test accuracy and F1-score**, while batch size 32 favored precision and specificity. The baseline batch size of 64 achieved the highest recall and validation performance. These findings are limited to the batch sizes evaluated and do not establish a universally optimal batch size.

## Experiment 5 — Cross-Cell-Type Generalization

Experiment 5 evaluates whether the baseline model can generalize to an independent cell type. The model is trained using DNase-seq data from the GM12878 human lymphoblastoid cell line and evaluated on data from primary CD4-positive, CD25-positive, alpha-beta regulatory T cells.

Although the experiment assesses performance across two different cell types, the datasets also differ in their data-processing pipelines and characteristics. Therefore, differences in performance cannot be attributed exclusively to biological variation between cell types.

The experiment uses the same hyperparameters as Experiment 1, keeping the model configuration fixed while changing the training and testing cell types.

### Model Configuration

| Parameter | Value |
|---|---:|
| Kernel size | 5 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 20 |
| Early-stopping patience | 5 |
| Sequence length | 389 |
| Cross-cell-type evaluation | Enabled |
| Best checkpoint epoch | 13 |
| Total epochs trained | 16 |

### Training Performance

The best checkpoint was selected at epoch 13, achieving a validation accuracy of 91.00% and a validation loss of 0.2179.

Training continued beyond epoch 13, but early stopping was triggered at epoch 16 after five consecutive epochs without an improvement in validation loss.

The training loss generally decreased throughout training, from 0.3639 at epoch 1 to 0.1902 at epoch 16. Training accuracy increased from 84.51% to 92.11%.

Validation performance fluctuated during training. The highest validation accuracy was achieved at epoch 13, while the lowest validation loss occurred at epoch 11 (0.2089). This distinction reflects the different criteria used for checkpoint selection and early stopping.

**Training results at the best checkpoint (epoch 13):**

| Metric | Result |
|---|---:|
| Training loss | 0.1995 |
| Training accuracy | 91.55% |
| Validation loss | 0.2179 |
| Validation accuracy | 91.00% |

### Training Graphs

The training graphs illustrate the model's learning behavior across epochs.

![Metric Graph for Exp5](assets/experiments/exp5/exp5_metrics.png)
- **Loss:** Training loss generally decreased throughout training, from 0.3639 at epoch 1 to 0.1902 at epoch 16. Validation loss reached its lowest value at epoch 11 (0.2089), before increasing and fluctuating during subsequent epochs. Early stopping was triggered at epoch 16 after five consecutive epochs without improvement in validation loss.
- **Accuracy:** Training accuracy increased overall from 84.51% at epoch 1 to 92.11% at epoch 16. Validation accuracy fluctuated during training, reaching its highest value of 91.00% at epoch 13. This was the selected best checkpoint.

![F1 Score Graph for Exp5](assets/experiments/exp5/exp5_f1_score.png)
- **F1-score:** The F1-score balances precision and recall. The model achieved a test F1-score of 86.33%, with recall (87.35%) slightly higher than precision (85.33%). The recall and precision values indicate that the model identified a high proportion of accessible regions while maintaining a relatively high proportion of correct predictions among regions classified as accessible.

### Test Set Evaluation

The best checkpoint was evaluated on the independent test cell type, which was not used for training, validation, checkpoint selection, or early stopping.

| Metric | Result |
|---|---:|
| Test loss | 0.1676 |
| Test accuracy | 93.04% |
| Precision | 85.33% |
| Recall | 87.35% |
| F1-score | 86.33% |
| Specificity | 94.96% |
| Matthews correlation coefficient (MCC) | 0.8167 |

The model achieved a test accuracy of 93.04% and an F1-score of 86.33% on the independent cell type. Its recall (87.35%) was slightly higher than its precision (85.33%), indicating that it identified most accessible regions while maintaining a relatively low rate of false-positive predictions.

The specificity of 94.96% indicates that the model correctly identified a high proportion of inaccessible regions. The MCC of 0.8167 indicates strong agreement between the model's predictions and the true labels.

### Dataset Differences and Experimental Limitations

Although both datasets use the GRCh38 reference genome, they differ in their processing pipelines and data characteristics.

- **Training dataset:** GM12878 (`ENCFF838MJD.bed`), processed using the Hotspot3 pipeline.
- **Test dataset:** Primary CD4+ CD25+ alpha-beta regulatory T cells (`ENCFF478ZBE.bed`), using a DNase-seq processing pipeline and narrowPeak format.

These differences introduce potential technical variation in addition to the biological differences between the cell types. Differences in peak-calling methods, dataset composition, and input characteristics may influence model performance.

As a result, the experiment does not isolate cell type as the only variable. The observed performance may reflect a combination of biological generalization and robustness to differences in data processing.

The 93.04% test accuracy should therefore be interpreted as performance on this particular independent regulatory T-cell dataset, rather than evidence of generalization across arbitrary cell types or experimental conditions.

Further experiments using additional cell types and consistently processed datasets would help distinguish biological generalization from technical robustness.

### Confusion Matrix

The confusion matrix shows the model's classification results on the independent test set. Rows represent true labels and columns represent predicted labels.

![Confusion Matrix for Exp5](assets/experiments/exp5/exp5_confusion_matrix.png)


| | Predicted Inaccessible | Predicted Accessible |
|---|---:|---:|
| Actual Inaccessible | 5,611 | 298 |
| Actual Accessible | 251 | 1,733 |

The model correctly classified:
- **5,611** inaccessible regions (true negatives).
- **1,733** accessible regions (true positives).

It incorrectly classified:
- **298** inaccessible regions as accessible (false positives).
- **251** accessible regions as inaccessible (false negatives).

The model achieved a recall of 87.35%, indicating that it correctly identified most accessible regions. Its precision of 85.33% shows that most regions predicted as accessible were correctly classified. The relatively small difference between false positives (298) and false negatives (251) suggests a fairly balanced pattern of classification errors.

Overall, the confusion matrix demonstrates strong classification performance on the independent cell type, with the model correctly identifying both accessible and inaccessible regions.

### Results Interpretation

Experiment 5 evaluated whether a model trained on DNase-seq data from the GM12878 lymphoblastoid cell line could generalize to an independent primary regulatory T-cell dataset.

The model achieved 93.04% test accuracy, an F1-score of 86.33%, and an MCC of 0.8167 on the independent test cell type.

Key findings:

- **Test accuracy:** 93.04%, demonstrating strong overall classification performance on the independent dataset.
- **Precision:** 85.33%, indicating that most regions predicted as accessible were correctly classified.
- **Recall:** 87.35%, showing that the model identified a high proportion of accessible regions.
- **Specificity:** 94.96%, indicating strong identification of inaccessible regions.
- **MCC:** 0.8167, demonstrating strong agreement between predicted and actual classifications.

The model used the baseline hyperparameters from Experiment 1 without tuning against the independent test cell type. The independent test data was not used for training, validation, checkpoint selection, or early stopping.

These results suggest that the model can identify patterns associated with DNA accessibility in an independent cell-type dataset. However, because the training and test datasets differ in both biological origin and data-processing pipeline, the experiment cannot determine how much of the observed performance is attributable to biological generalization versus robustness to technical differences.

Overall, Experiment 5 demonstrates promising performance on an independent cell-type dataset. Further evaluation across additional cell types and consistently processed datasets is necessary to establish broader biological generalizability.

## Experiment — Frozen-Backbone Training

Experiment — Frozen-Backbone Training investigates whether the pretrained convolutional feature extractor from Experiment 1 can be reused for a new classification task without updating its weights. The best checkpoint from Experiment 1 was loaded, the convolutional backbone was frozen, and the remaining classification layers were trained.

### Model Configuration

| Parameter | Value |
|---|---:|
| Pretrained experiment | Experiment 1 |
| Pretrained checkpoint | `Experiment_1/checkpoints/best.pth` |
| Kernel size | 5 |
| Learning rate | 0.001 |
| Batch size | 64 |
| Maximum epochs | 20 |
| Sequence length | 188 |
| Random seed | 1 |
| Best checkpoint epoch | 7 |
| Total epochs trained | 9 |

### Training Performance

Training stopped after 9 epochs through early stopping. The best checkpoint was selected at epoch 7 based on validation accuracy, reaching 77.77% validation accuracy and a validation loss of 0.4699.

| Metric | Epoch 7 |
|---|---:|
| Training loss | 0.4710 |
| Training accuracy | 77.61% |
| Validation loss | 0.4699 |
| Validation accuracy | 77.77% |

### Training Graphs

![Training metrics](assets/experiments/frozen_backbone/frozen_backbone_metrics.png)


The training history shows that the model made most of its progress during the initial epochs. Training accuracy increased from 74.02% in epoch 1 to 77.71% in epoch 5, while validation accuracy improved from 77.16% to 77.64% over the same period.

After epoch 5, both accuracy curves largely plateaued. Validation accuracy reached its highest value of 77.77% at epoch 7, but the improvement over earlier epochs was marginal. Training loss generally decreased from 0.5144 to 0.4617 by epoch 9, although validation loss fluctuated rather than improving consistently. Its lowest value was 0.4657 at epoch 4, compared with 0.4699 at the selected checkpoint in epoch 7.

The relatively small difference between training and validation accuracy suggests that the model did not develop a substantial training-validation performance gap. However, the limited improvement across later epochs indicates that training the classification layers alone produced only modest gains with the frozen feature extractor.

![F1-score](assets/experiments/frozen_backbone/frozen_backbone_f1_score.png)
The F1-score curve provides another view of the model's classification performance by balancing precision and recall. The test F1-score was 82.58%, indicating that the model maintained a relatively strong balance between these metrics despite its lower specificity. However, the high recall did not translate into a higher F1-score because the false-positive predictions reduced precision. This shows that the model's tendency to classify regions as accessible limited its overall classification balance.

### Test Set Evaluation

The selected checkpoint was evaluated on the held-out test set.

| Metric | Result |
|---|---:|
| Test loss | 0.4536 |
| Test accuracy | 79.86% |
| Precision | 77.42% |
| Recall | 88.48% |
| F1-score | 82.58% |
| Specificity | 69.74% |

The model achieved 79.86% test accuracy and an F1-score of 82.58%. Recall was substantially higher than specificity (88.48% versus 69.74%), indicating that the model was more effective at identifying accessible regions than correctly rejecting inaccessible regions.

The difference between precision and recall also reflects this behavior: while the model detected most accessible regions, a considerable proportion of its positive predictions were false positives.

### Confusion Matrix

![Confusion Matrix](assets/experiments/frozen_backbone/frozen_backbone_confusion_matrix.png)

| | Predicted Inaccessible | Predicted Accessible |
|---|---:|---:|
| Actual Inaccessible | 537 | 233 |
| Actual Accessible | 104 | 799 |

The confusion matrix contains 1,336 correct predictions and 337 incorrect predictions.

- **True negatives: 537** — inaccessible regions correctly classified as inaccessible.
- **True positives: 799** — accessible regions correctly classified as accessible.
- **False positives: 233** — inaccessible regions incorrectly classified as accessible.
- **False negatives: 104** — accessible regions incorrectly classified as inaccessible.

The model produced more than twice as many false positives as false negatives. Specifically, it misclassified 233 of the 770 inaccessible regions, while missing 104 of the 903 accessible regions. This explains the high recall but comparatively low specificity.

The results suggest that the frozen-backbone model tends to favor accessible predictions. Although this behavior allows it to identify a large proportion of accessible regions, it comes at the cost of incorrectly labeling more inaccessible regions.

### Comparison with the Experiment 1 Baseline

| Metric | Experiment 1 Baseline | Frozen Backbone |
|---|---:|---:|
| Test accuracy | 84.46% | 79.86% |
| Precision | 80.08% | 77.42% |
| Recall | 86.36% | 88.48% |
| F1-score | 83.10% | 82.58% |
| Specificity | 82.94% | 69.74% |
| MCC | 0.6892 | 0.5969 |

Compared with the Experiment 1 baseline, frozen-backbone training increased recall by 2.12 percentage points but reduced test accuracy by 4.60 percentage points. Precision decreased by 2.66 percentage points, F1-score by 0.52 percentage points, and specificity by 13.20 percentage points.

The largest difference was in specificity, reflecting the increase in false-positive predictions. The frozen-backbone model missed fewer accessible regions, but it was substantially less effective at distinguishing inaccessible regions from accessible ones.

### Key Findings

- Freezing the pretrained convolutional backbone allowed the classification layers to be trained, but validation performance plateaued relatively early.
- The training and validation accuracy curves remained close, with no substantial divergence during the nine training epochs.
- The model achieved 88.48% recall, higher than the Experiment 1 baseline, but this came with a specificity of only 69.74%.
- The confusion matrix confirms a strong tendency toward false-positive predictions, with 233 false positives compared with 104 false negatives.
- Overall, frozen-backbone training did not match the baseline's balanced classification performance. Updating the convolutional feature extractor during training appears important for achieving better discrimination between accessible and inaccessible regions in this experiment.

The training and validation curves show a relatively small performance gap, providing little evidence of substantial overfitting. Instead, the model's modest accuracy and early performance plateau suggest limited learning capacity or adaptation under the frozen-backbone constraint. Since the convolutional layers could not update their pretrained feature representations, the classification layers had to adapt to the new dataset using fixed features. The confusion matrix also reveals a tendency toward accessible predictions, with considerably more false positives than false negatives. This suggests that the frozen feature representations were less effective at distinguishing inaccessible regions in this dataset. However, the results alone do not establish whether this behavior is caused by underfitting or limitations in the transferred representations.

## Grid Search

A grid search was implemented to evaluate combinations of CNN hyperparameters and identify a promising model configuration. The search explores different learning rates, batch sizes, and kernel sizes across 12 configurations.

Each configuration is trained and evaluated independently using the same chromosome-based data splits. The best configuration is selected based on validation accuracy, while test-set metrics are used for final performance evaluation.

For the complete search configuration, results, and analysis, see the [Grid Search Documentation](grid_search.md).

### Cross-Experiment Label Overlap Audit

To assess potential label inconsistencies when combining datasets from
multiple cell types, sampled negative sequences from each standard
experiment were compared against positive sequences from the other
three experiments.

The audit identified 51 potential overlaps among 23,707 negative
sequences (0.22% overall). Individual experiment overlap rates ranged
from 0.07% to 0.37%.

These overlaps represent potential cross-dataset label conflicts,
rather than confirmed mislabels, because chromatin accessibility
is cell-type-dependent.

Given the low observed overlap rate, the existing experiments were
retained without retraining.

### Training Behavior

Checkpoint selection and early stopping use separate criteria:

- **Best checkpoint:** Selected using the highest validation accuracy.
- **Early stopping:** Monitors validation loss and configured patience.

Consequently, the best-checkpoint epoch may differ from the epoch at which early stopping occurs.

## Evaluation Metrics

The project evaluates classification performance using the following metrics:

| Metric | Description |
|---|---|
| **Accuracy** | Proportion of all predictions that are correct. |
| **Precision** | Proportion of predicted accessible regions that are truly accessible. |
| **Recall** | Proportion of truly accessible regions correctly identified. |
| **F1-score** | Harmonic mean of precision and recall. |
| **Specificity** | Proportion of truly inaccessible regions correctly identified. |
| **MCC** | Balanced metric calculated using true positives, true negatives, false positives, and false negatives. |
