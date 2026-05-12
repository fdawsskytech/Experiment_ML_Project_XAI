# Analysis

## Scope

This analysis follows the structure of the original paper's experiment sections listed in the README, but it is not an exact dataset-level reproduction of the paper. The repository workspace does not contain the `multi_polarity_*` datasets referenced by the README, so the experiments were executed on the available `religion` dataset instead.

The experimental logic remained the same, but execution was made lighter with smaller `max_examples`, lower LIME sampling budgets, and relaxed generation settings for section 5.4. These choices affect variance and absolute values, but they still allow a meaningful qualitative comparison between explainers.

## Section 5.2

The goal here is to measure how well each explainer recovers the truly relevant features used by the classifier.

Observed pattern:

- For `l1logreg`, `greedy` achieved the highest score (`0.8148`), followed closely by `LIME` (`0.7778`) and `Parzen` (`0.7407`). `random` collapsed to near zero (`0.0556`), which is the expected sanity check.
- For `tree`, `Parzen` was highest (`0.8889`), followed by `LIME` (`0.6667`), then `greedy` (`0.3333`), while `random` again failed (`0.0`).

Interpretation:

- The random baseline behaves as expected and validates that the task is non-trivial.
- On this dataset and with this reduced-sample regime, `LIME` remains competitive but is not always the top method. That differs from the strong general emphasis in the paper, which is not surprising because the paper's main results depend on different datasets, more complete runs, and a broader evaluation setup.
- The split between `l1logreg` and `tree` suggests the quality of a local explanation method depends materially on the underlying decision surface.

## Section 5.3

This section tests whether explanations help identify predictions that should not be trusted after hiding a subset of features.

Observed pattern:

- For `logreg` and `svm`, both `LIME` and `Parzen` achieved perfect precision/recall/F1 under the fast evaluation settings, while `random` and `greedy` dropped to zero.
- For `tree`, `LIME` remained best with `F1 = 0.9231`, and `Parzen` was second with `F1 = 0.7692`. `random` and `greedy` again failed.

Interpretation:

- The qualitative ordering is consistent with the paper's motivation: explanation-based methods are substantially more useful than random selection for detecting untrustworthy behavior.
- `LIME` is the most stable performer across the completed 5.3 runs. `Parzen` can match or nearly match it in some cases, but it is less consistently dominant.
- The `tree` result is the most informative one in this reduced reproduction because it includes non-zero suspect predictions. There, the gap between `LIME` and `Parzen` is visible and aligns with the paper's claim that local faithful explanations can be more actionable for trust assessment.

## Section 5.4

This section compares whether the picked explanations help users choose the better classifier.

Observed pattern:

- `random_pick = 1.0`
- `submodular_pick = 1.0`

Interpretation:

- These values should be treated cautiously because section 5.4 had to be reduced to a single generated comparison artifact in order to complete within session constraints.
- With only one effective comparison unit, both picking strategies become unstable estimators and cannot support a strong conclusion.
- The result is usable as a pipeline verification that section 5.4 now runs under Python 3 after the fixes, but it is not strong evidence for or against the original paper's broader claim about submodular pick.

## Overall conclusion

Within the available workspace constraints, the reproduction supports the paper's central qualitative message:

- explanation methods are meaningfully better than random baselines,
- `LIME` is consistently strong in trust-related evaluation,
- performance varies with model family and dataset,
- exact numeric agreement with the paper should not be expected without the original multi-domain polarity datasets and full-budget runs.

## Main deviations from the paper

- Different dataset: `religion` instead of the README's `multi_polarity_*` datasets.
- Reduced runtime budget: smaller `max_examples` and `num_samples`.
- Section 5.4 used relaxed tree-pair search constraints to guarantee artifact generation.
- `random_forest` in section 5.3 was not included in the final structured summary because the original default setup is too slow for an end-to-end in-session run.

## Reliability note

These results are best interpreted as a faithful procedural reproduction on the available dataset, not a strict numerical replication of the published paper.
