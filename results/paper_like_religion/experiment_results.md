# Results Summary

This folder contains a paper-like reproduction of the experiments described in the project README, executed on the available `religion` dataset.

## What was run

### Section 5.2
Command family:

`python evaluate_explanations.py -d religion -a {l1logreg,tree} -e {lime,parzen,greedy,random}`

Runtime-adjusted options used in this reproduction:

- `-m 10`
- `-s 300`

### Section 5.3
Command family:

`python data_trusting.py -d religion -a {logreg,svm,tree} -k 10 -u 0.25 -r 1`

Runtime-adjusted options used in this reproduction:

- `-m 8` to `-m 10`
- `-s 120` to `-s 200`

### Section 5.4
Command family:

- `python generate_data_for_compare_classifiers.py -d religion -o out_comparing -k 10 -r 1 -m 1 -s 50 --max_tree_search_iters 30 --max_train_acc_gap 1 --min_test_acc_gap 0`
- `python compare_classifiers.py -d religion -o out_comparing -k 10 -n 10 -p random -r 1`
- `python compare_classifiers.py -d religion -o out_comparing -k 10 -n 10 -p submodular -r 1`

Generated artifact:

- `out_comparing/comparing_religion_10_0.pickle`

## Numeric results

### Section 5.2: Explanation recovery average test score

| Algorithm | LIME | Parzen | Greedy | Random |
| --- | ---: | ---: | ---: | ---: |
| l1logreg | 0.7778 | 0.7407 | 0.8148 | 0.0556 |
| tree | 0.6667 | 0.8889 | 0.3333 | 0.0000 |

### Section 5.3: Trust metrics

#### logreg

- suspect predictions mean: `0.0`
- precision: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`
- recall: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`
- f1: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`

#### svm

- suspect predictions mean: `0.0`
- precision: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`
- recall: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`
- f1: `LIME=1.0`, `parzen=1.0`, `random=0.0`, `greedy=0.0`

#### tree

- suspect predictions mean: `2.0`
- precision: `LIME=0.8571`, `parzen=0.7143`, `random=0.0`, `greedy=0.0`
- recall: `LIME=1.0`, `parzen=0.8333`, `random=0.0`, `greedy=0.0`
- f1: `LIME=0.9231`, `parzen=0.7692`, `random=0.0`, `greedy=0.0`

### Section 5.4: Model-selection mean accuracy

- random pick: `1.0`
- submodular pick: `1.0`

## Files in this folder

- `section_5_2.log`: raw logs for section 5.2
- `section_5_3.log`: raw logs for section 5.3
- `section_5_4_generate.log`: section 5.4 generation marker
- `section_5_4_compare.log`: raw logs for section 5.4 comparisons
- `summary_metrics.json`: structured metrics
- `section_5_2_scores.png`: figure for section 5.2
- `section_5_3_precision.png`, `section_5_3_recall.png`, `section_5_3_f1.png`: figures for section 5.3
- `section_5_4_scores.png`: figure for section 5.4
