# Reviewer revision package

The original manuscript and original experiments are unchanged. The new manuscript, supplementary evidence and reviewer response are produced by `build_revision.py` from saved numerical outputs. The DOCX builder requires the bundled document runtime and python-docx. Word PDF exports and Poppler PNGs are internal visual QA artifacts, not research measurements.

## Scientific scope

- Religion: a local reproduction audit plus an explicitly new common-intersection diagnostic, not a faithful replication of the original LIME paper.
- Four models use a common 2,000-feature vocabulary, 60 stratified held-out examples, 500 LIME samples, 10 shared masks, and 3 LIME explanation seeds.
- Exact-text duplicate leakage is removed in the new diagnostic. This does not establish absence of thread-level leakage.
- SMS: independently downloaded UCI SMS Spam Collection, exact-text deduplication, fixed stratified 1,200/300 train/test samples, 30 balanced explanation cases.
- SMS BoW: LIME, exact linear log-odds SHAP with a zero reference, and Random.
- SMS BERT: frozen bert-base-uncased mean-pooled encoder and fitted logistic head, LIME ridge implementation, Integrated Gradients and Random. No end-to-end fine tuning is claimed.
- BERT uses token-position [MASK] replacement, not word-vocabulary deletion. Cross-representation F1 values are not directly controlled comparisons.
- Selected old images are qualitative only. The manually assigned image-stability proxy is not used as numerical evidence.

## Run order

Use the original project's `.venv/Scripts/python.exe` for the non-transformer scripts. They import the original `load_datasets.py` and `explainers.py` read-only.

```powershell
.venv/Scripts/python.exe revision_reviewers_20261108/audit_experiment.py
.venv/Scripts/python.exe revision_reviewers_20261108/analyze_results.py
.venv/Scripts/python.exe revision_reviewers_20261108/threshold_audit.py
```

The SMS archive is downloaded from `https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip` and stored locally as `sms_spam.zip`. The transformer environment has CPU PyTorch and Transformers installed; the pretrained checkpoint is already cached locally. Exact versions are in `validation_report.json` and `sms_results.json`. Run `expanded_sms.py` in that environment, followed by the remaining analyses in the project environment:

```powershell
& 'C:/Users/USER/AppData/Local/Programs/Python/Python311/python.exe' revision_reviewers_20261108/expanded_sms.py
& 'C:/Users/USER/AppData/Local/Programs/Python/Python311/python.exe' revision_reviewers_20261108/refine_ig.py
.venv/Scripts/python.exe revision_reviewers_20261108/sms_bow_comparison.py
.venv/Scripts/python.exe revision_reviewers_20261108/verify_sms_bow_model.py
.venv/Scripts/python.exe revision_reviewers_20261108/sms_statistics.py
.venv/Scripts/python.exe revision_reviewers_20261108/validate_package.py
```

The BERT embedding cache is specific to the saved corpus, split, model and tokenizer configuration. The cached checkpoint snapshot is `86b5e0934494bd15c9632b12f734a8a67f723594`. If the corpus, split or model changes, use a fresh output directory rather than reusing the cache. The scripts are deterministic given the recorded runtime and seed settings; hardware/library differences can introduce numeric variation. `expanded_sms.py` resumes completed explanation IDs. `refine_ig.py` preserves the initial 24-interval records and recomputes cases exceeding a 0.005 completeness-residual tolerance using 32, 64 and up to 128 Gauss-Legendre nodes. Residuals still exceeding 0.005 trigger adaptive eight-node Gauss-Legendre integration (segment tolerance 0.0025 times segment width, maximum depth eight). The final paper and SMS statistics use `sms_results_refined.json`.

## Statistical interpretation

All new mistrust metrics define a label flip as positive. Legacy trusted-positive F1 is separately named. Primary confidence intervals and paired tests resample/swap at document level and retain all mask rounds. They condition on the trained model, split, realized masks and first explanation seed. The 600 Religion decisions per method are 60 documents measured ten times, not 600 independent documents. SMS similarly has 30 documents measured ten times. Explanatory samples are class-balanced and do not estimate natural class prevalence.

`statistical_analysis.json` contains the 12 primary Holm-corrected contrasts. `sms_statistics.json` uses a separate exploratory four-comparison family. `sensitivity.csv` contains all Religion q/k/method cells. `threshold_audit.json` reconstructs legacy-style weighted-surrogate decision rules on the new matched models; it is not the old run. The exploratory `legacy_paired_statistics.json` is not used in the revised manuscript.

## Publication handoff

The three DOCX files are the manuscript, supplementary evidence and point-by-point response. Deposit the code and numerical records alongside the paper before claiming public availability. These new outputs have not been uploaded or submitted anywhere by this task.
