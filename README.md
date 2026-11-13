# Code and numerical evidence

This archive accompanies the editor revision. It is prepared for deposition; it has not been uploaded and does not have a DOI. The original project license is retained in LICENSE.md. Third-party datasets retain their own terms and attribution; the software license does not relicense those datasets.

## Layout and provenance

Run commands from the extracted archive root. The folder revision_reviewers_20261108 contains the experiment drivers and saved outputs. The original project modules are at the root. The exact local religion_dataset is included to preserve the documented local split; it is not the standard scikit-learn by-date split. Dataset hashes and retained indices are in dataset_audit.json. SMS was downloaded from https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip (UCI DOI 10.24432/C5CC84). The original DOCX is included solely as a provenance input for the unchanged-source hash check. It is superseded by the editor-revision manuscript.

The legacy image scripts are supplied for provenance only. In particular generate_lime_stability_chart.py contains illustrative assigned values; it must not be used as measured image-stability evidence. No new quantitative image validation is asserted.

## Environments

Recorded non-transformer environment: Python 3.11.1, numpy 2.4.4, scipy 1.17.1, scikit-learn 1.8.0. Recorded transformer environment: Python 3.11.1, scikit-learn 1.5.2, torch 2.4.1+cpu and transformers 4.44.2. Use separate environments because the scikit-learn versions differ. Validation_report.json and sms_results_refined.json retain the recorded versions. The existing project requirements.txt is broad; the recorded exact versions above define the reported runs. Install requirements and acquire bert-base-uncased through Hugging Face before rerunning the transformer scripts. Checkpoint snapshot: 86b5e0934494bd15c9632b12f734a8a67f723594.

## Execution

In the non-transformer environment:
```
python revision_reviewers_20261108/audit_experiment.py
python revision_reviewers_20261108/analyze_results.py
python revision_reviewers_20261108/threshold_audit.py
```
In the transformer environment:
```
python revision_reviewers_20261108/expanded_sms.py
python revision_reviewers_20261108/refine_ig.py
```
Then in the non-transformer environment:
```
python revision_reviewers_20261108/sms_bow_comparison.py
python revision_reviewers_20261108/verify_sms_bow_model.py
python revision_reviewers_20261108/sms_statistics.py
python revision_reviewers_20261108/validate_package.py
python revision_reviewers_20261108/equal_length_analysis.py
```
Work on an extracted copy when rerunning: the drivers write their outputs beside themselves. expanded_sms.py resumes saved cases; start from a fresh output copy without saved SMS result/cache files for a complete new run. The BERT embedding cache is valid only for the exact saved corpus, model and split. refine_ig.py refines completeness residuals; sms_statistics.py uses sms_results_refined.json. Equal_length_analysis.py uses saved Religion explanations, identical masks and truth, and requires no new model inference.

## Interpretation and validation

Historical trusted-positive scores and the new mistrusted-positive intersection diagnostic use different rules. Counts are pooled before F1. Religion has 60 documents with 10 masks each; SMS explanations use 30 documents with 10 masks each. Bootstrap/permutation inference clusters by document and conditions on the fitted model, split, masks and explanation seed. Equal-length sensitivity uses each document's minimum available set size across the four methods; it is descriptive and does not prove universal metric neutrality. See README in the revision folder for further methodological detail. Numerical validation and equal-length assertions pass in the recorded environments. Checksums identify the exact packaged files; environment recreation in a fresh machine has not been independently tested.
