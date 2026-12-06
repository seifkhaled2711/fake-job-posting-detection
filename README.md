# fake-job-posting-detection
Fake Job Posting Detection - Basic of AI Skills project

## Final comparison and discussion

### Experimental setup
All models use the same train / validation / test split (70/15/15, stratified), the same seed (42), the same input length (`max_len` = 256) and the same training budget (3 epochs, batch size 16, same learning rate and class weights; see `config.json`). The six transformers were trained and timed on the same GPU type (Tesla T4); the two TF-IDF baselines ran on a CPU. The test set was used once per model. Because the test set contains only 107 fake postings, one posting changes recall by about 0.9 percentage points.

### Results (test set, fake class, validation-tuned threshold)

| Model | F1 | Recall | PR-AUC | Missed fakes (FN) | False alarms (FP) | Size (MB) | Inference (ms/posting) | Training (s) |
|---|---|---|---|---|---|---|---|---|
| DistilBERT | **0.790** | **0.776** | **0.880** | 24 | 20 | 287.9 | 2.50 | 256 |
| TF-IDF + Linear SVM | 0.787 | 0.673 | 0.842 | 35 | 4 | 2.6 | 0.63 | 14 |
| TF-IDF + Logistic Regression (primary baseline) | 0.785 | 0.682 | 0.840 | 34 | 6 | 2.6 | 0.59 | 14 |
| BERT | 0.758 | 0.673 | 0.848 | 35 | 11 | 438.0 | 3.49 | 471 |
| DeBERTa-v3-small | 0.663 | 0.589 | 0.734 | 44 | 20 | 567.6 | 4.32 | 484 |
| ELECTRA-small | 0.646 | 0.589 | 0.685 | 44 | 25 | 54.3 | 1.95 | 125 |
| RoBERTa | 0.621 | 0.505 | 0.681 | 53 | 13 | 498.7 | 3.79 | 508 |
| ALBERT | 0.603 | 0.589 | 0.603 | 44 | 39 | 46.7 | 5.90 | 611 |

FN and FP counts are reconstructed from precision and recall (up to rounding). PR-AUC does not depend on the threshold.

### Which model is best, and why
DistilBERT is the best model on every quality measure: F1 0.790, recall 0.776 and PR-AUC 0.880. Its clearest advantage over the primary baseline is recall: it finds 83 of the 107 fake postings against 73 for the baseline (+9.3 points). The price is more false alarms (20 against 6). Its F1 advantage (+0.6 points) is within the random variation of a test set with 107 fake postings. The 95% confidence interval of its recall (0.688 to 0.844) only just excludes the baseline recall (0.682), so the recall gain is suggestive rather than proven.

### Transformers versus the baseline
The TF-IDF baseline is a strong competitor. Only DistilBERT scores above it, and BERT performs about the same (F1 0.758, recall 0.673; the baseline recall lies inside BERT's confidence interval). The other four transformers (DeBERTa, ELECTRA, RoBERTa, ALBERT) are clearly worse: their recall is 9 to 18 points lower than the baseline and the baseline recall lies above their confidence intervals. Under our protocol, a larger or more modern model was therefore not better.

### Trade-off between accuracy, size and speed
- The baseline reaches almost the same F1 as DistilBERT with a model about 100 times smaller (2.6 MB against 287.9 MB), which is the best cost-efficiency in the comparison. Its precision is also higher (only 4 to 6 false alarms).
- DistilBERT is the best transformer in accuracy and the most economical of the large ones: BERT, RoBERTa and DeBERTa are 1.5 to 2 times larger and slower and are not more accurate.
- ALBERT is the smallest transformer but the slowest to train (611 s) and to run (5.90 ms): sharing weights between layers saves memory, not computation. ELECTRA is the fastest and smallest of the useful-size models but has lower accuracy.
- Inference times of the baselines (CPU) and transformers (GPU) are not directly comparable, and the ratios in the comparison table understate how much slower the transformers would be on a CPU. Inference time includes tokenization.
- Which model to prefer depends on the cost of an error. If flagged postings are reviewed by a person, finding more fake postings (recall) matters most and DistilBERT is the better choice. If flagged postings are removed automatically, false alarms matter most and the TF-IDF models (4 to 6 false alarms) are preferable.

### Why four models scored lower
We did not tune hyperparameters per model: every model used the same 3 epochs, learning rate and class weights. This may suit some models badly. For ALBERT we saw it directly: its training loss did not decrease during the first two epochs and its validation F1 was still rising at the last epoch (0.635), so its budget was too short. For DeBERTa, ELECTRA and RoBERTa a similar cause is plausible but we have not verified it. We kept the shared budget because changing it for one model after seeing the test results would make the comparison unfair.

### Errors shared by the models
Of the 107 fake postings, 42 were detected by all six transformers and 17 (16%) were missed by all six; the rest were detected by some models only. The postings missed by every model look like ordinary job ads (for example an intern assistant, a marketing database consultant, an iSeries team lead, a credit and collections clerk, a Java developer), so a text-only model has no clear signal to use. This suggests a ceiling for text-based detection on this dataset, possibly with some label noise. Since 90 postings were found by at least one transformer, the models also make partly different errors.

### Limitations
The test set has only 107 fake postings, so differences of one or two points are not reliable. Each model was trained once with one seed. Texts are cut at 256 tokens, so the end of most postings (usually requirements and benefits) is not seen by the transformers. The explainability results (LIME) showed that the transformers can rely on industry words such as "oil" and "gas" rather than on scam wording, which is a risk for generalization. Results come from one dataset (EMSCAD) and period.
