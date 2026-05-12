# Option B Results And Analysis

## Scope

This Option B extension follows the main paper's general goal of comparing model behavior on text classification, but adapts it to the dataset actually available in this workspace: `religion`.

Instead of reproducing sections 5.2 to 5.4 again, this extension focuses on:

- model comparison,
- a parameter/configuration change at the feature level,
- classification performance plus runtime.

The original project files were left unchanged. A separate script was added for this work:

- `option_b_model_comparison.py`

This script compares four classifiers on the `religion` dataset using two text representations:

- `binary_bow`: binary bag-of-words, close to the original repository style,
- `tfidf`: TF-IDF with unigram and bigram features.

Dataset split used by the repository loader:

- training set: `1310` documents,
- test set: `328` documents,
- balanced test labels: `164` atheism and `164` christianity.

## Metrics Summary

| Rank | Model | Vectorizer | Accuracy | Precision | F1 | Training Time (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 1 | `logreg` | `binary_bow` | `0.9573` | `0.9412` | `0.9581` | `0.9048` |
| 2 | `svm_rbf` | `binary_bow` | `0.9482` | `0.9349` | `0.9489` | `31.3039` |
| 3 | `logreg` | `tfidf` | `0.9421` | `0.9618` | `0.9408` | `0.5382` |
| 4 | `tree` | `binary_bow` | `0.9207` | `0.9313` | `0.9198` | `1.6223` |
| 5 | `tree` | `tfidf` | `0.9024` | `0.8882` | `0.9042` | `3.4230` |
| 6 | `random_forest` | `binary_bow` | `0.8841` | `0.8387` | `0.8914` | `1.1944` |
| 7 | `random_forest` | `tfidf` | `0.8689` | `0.8135` | `0.8796` | `1.3117` |
| 8 | `svm_rbf` | `tfidf` | `0.7652` | `0.7023` | `0.7968` | `82.4662` |

## Confusion Matrix Highlights

Rows are true labels in this order:

- `atheism`
- `christianity`

Columns are predicted labels in the same order.

### Best overall: `logreg + binary_bow`

Confusion matrix:

```text
[[154, 10],
 [  4, 160]]
```

Interpretation:

- only `14` total mistakes out of `328`,
- very strong balance across both classes,
- fewer missed `christianity` examples than the TF-IDF logistic version.

### Fastest model: `logreg + tfidf`

Confusion matrix:

```text
[[158,  6],
 [ 13, 151]]
```

Interpretation:

- highest precision among all runs,
- it makes fewer false positives for `christianity`,
- but it misses more true `christianity` examples than `binary_bow` logistic regression.

### Weakest run: `svm_rbf + tfidf`

Confusion matrix:

```text
[[100, 64],
 [ 13, 151]]
```

Interpretation:

- the model predicts `christianity` too often,
- `64` atheism documents are flipped into the christianity class,
- runtime is also by far the worst.

## Why The Results Differ

### 1. Sparse text features favor linear behavior

The `religion` dataset is a classic sparse text classification problem. In this setting, a linear model such as logistic regression often performs very well because the signal is carried by word presence and absence. That is exactly what happened here:

- `logreg + binary_bow` was the best overall,
- `logreg + tfidf` stayed very competitive and was the fastest.

This matches long-standing text classification practice: linear models are often more natural than complex nonlinear models in high-dimensional lexical spaces.

### 2. Binary bag-of-words preserved the strongest signal

The best result came from `binary_bow`, not `tfidf`. That suggests that on this dataset, simply knowing whether key words appear is more useful than reweighting them by document frequency.

In other words, distinctive vocabulary appears to matter more than term frequency scaling.

### 3. Tree-based models lost some of the linear text signal

Decision trees and random forests performed reasonably, but they trailed logistic regression. That is expected because tree models must partition a very high-dimensional sparse space, which is often harder than fitting a linear separator.

The random forest results show this clearly:

- `random_forest + binary_bow` confusion matrix was `[[134, 30], [8, 156]]`,
- the main weakness was false positives on `atheism`, which were frequently pushed into `christianity`.

So the forest was able to recover much of the positive class, but it was less selective.

### 4. RBF SVM became expensive, and under one setting unstable

The RBF SVM with `binary_bow` was accurate, but it was much slower than logistic regression.

The RBF SVM with `tfidf` was the worst combination by a large margin. This likely happened because:

- RBF kernels are expensive on large sparse feature spaces,
- the chosen `C` and `gamma` values are inherited from the old experiment style and are not tuned for this exact representation,
- `probability=True` adds extra computational cost.

So this is not evidence that SVMs are always weak for text. It is evidence that this specific nonlinear SVM configuration is a poor fit for this dataset-feature pairing.

## What Worked

- Logistic regression worked best overall and gave the strongest balance between accuracy, F1, and runtime.
- Binary bag-of-words was the strongest representation for this dataset.
- TF-IDF still worked well with logistic regression and gave the fastest training time.
- Decision trees were acceptable as interpretable baselines and stayed well above random-chance behavior.
- The new standalone pipeline successfully generated structured metrics, summary files, bar charts, and per-model confusion matrices.

## What Failed

- `svm_rbf + tfidf` failed as a practical option because it was both slow and clearly less accurate.
- Random forests produced too many false positives for the `christianity` class compared with logistic regression.
- Tree-based methods were not competitive enough to be the preferred final model on this dataset.
- Using a more complex nonlinear kernel did not buy better quality here; it mostly increased cost.

## Relation To The Main Paper

The paper emphasizes trust, interpretability, and model behavior differences rather than claiming one algorithm always wins on every dataset. This Option B extension supports that general message:

- model choice matters materially,
- representation choice also matters,
- strong performance can come from simpler models when the feature space matches the problem structure.

In this workspace, the most reliable outcome came from a simpler, more classical text setup rather than the most complex classifier.

## Output Files

Generated artifacts in this folder:

- `summary_metrics.json`
- `summary_metrics.csv`
- `metrics_comparison.png`
- `training_time_comparison.png`
- `confusion_logreg_binary_bow.png`
- `confusion_logreg_tfidf.png`
- `confusion_svm_rbf_binary_bow.png`
- `confusion_svm_rbf_tfidf.png`
- `confusion_tree_binary_bow.png`
- `confusion_tree_tfidf.png`
- `confusion_random_forest_binary_bow.png`
- `confusion_random_forest_tfidf.png`

## Conclusion

For this Option B extension on the available `religion` dataset, the best practical configuration was:

- classifier: `logreg`
- representation: `binary_bow`

It achieved the best F1 and accuracy while staying very fast. The main failure case was the nonlinear SVM on TF-IDF, which shows that extra complexity does not automatically improve results.