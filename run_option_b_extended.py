"""
run_option_b_extended.py
========================
Option B: Extended model comparison on the Religion dataset.

Models    : Random Forest (RF), Logistic Regression L2 (LR),
            K-Nearest Neighbours (NN), SVM with RBF kernel (SVM)
Explainers: LIME, Parzen, Greedy, Random

Per the LIME paper sections 5.2 / 5.3 methodology:
  - Classification metrics  : accuracy, F1, precision, training time
  - Data-trusting experiment : precision / recall / F1 per explainer

Outputs → results/option_b_extended/
"""

import json, time, random, collections
from pathlib import Path
import numpy as np
import scipy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                              confusion_matrix, ConfusionMatrixDisplay)
from sklearn import ensemble, linear_model, svm, neighbors
import warnings
warnings.filterwarnings("ignore")

from load_datasets import LoadDataset
import explainers as exp_mod
import parzen_windows as pz

# ── Constants ─────────────────────────────────────────────────────────────────
SEED                  = 42
DATASET               = "religion"
NUM_FEATURES          = 10
NUM_ROUNDS            = 5         # untrustworthy feature sets per model
PERCENT_UNTRUSTWORTHY = 0.25
NUM_SAMPLES_LIME      = 500       # LIME perturbation samples (reduced for speed)
MAX_EXPLAIN           = 30        # max test examples to explain
# Per-model LIME sample and max-explain overrides (slow models need far fewer)
LIME_SAMPLES_OVERRIDE   = {"neighbors": 50}
MAX_EXPLAIN_OVERRIDE    = {"neighbors": 5}
CLASS_NAMES           = ["atheism", "christianity"]

OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "option_b_extended"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_KEYS   = ["random_forest", "logreg_l2", "neighbors", "svm"]
MODEL_LABELS = {
    "random_forest": "Random Forest (RF)",
    "logreg_l2":     "LogReg L2 (LR)",
    "neighbors":     "K-NN (NN)",
    "svm":           "SVM RBF",
}
EXPLAINER_NAMES = ["LIME", "parzen", "greedy", "random"]
PARZEN_SIGMAS   = {"random_forest": 1.0, "logreg_l2": 1.0, "neighbors": 1.0, "svm": 1.0}
PALETTE = {"LIME": "#2E86AB", "parzen": "#F18F01", "greedy": "#C73E1D", "random": "#888888"}


def get_model(name):
    if name == "random_forest":
        return ensemble.RandomForestClassifier(
            n_estimators=100, max_depth=5, n_jobs=-1, random_state=SEED)
    if name == "logreg_l2":
        return linear_model.LogisticRegression(penalty="l2", C=1.0,
                                               max_iter=2000, random_state=SEED)
    if name == "neighbors":
        # Use ball_tree + top features for tractable LIME perturbation calls
        return neighbors.KNeighborsClassifier(n_neighbors=5, algorithm="ball_tree",
                                              metric="euclidean", n_jobs=1)
    if name == "svm":
        return svm.SVC(probability=True, kernel="rbf", C=10, gamma=0.001)
    raise ValueError(name)


# KNN uses a reduced vocabulary for tractable LIME perturbation calls
KNN_MAX_FEATURES = 2000
knn_vectorizer   = CountVectorizer(lowercase=False, binary=True,
                                   max_features=KNN_MAX_FEATURES)


# ── Load & vectorise ──────────────────────────────────────────────────────────
print("Loading religion dataset …")
random.seed(SEED); np.random.seed(SEED)
train_data, train_labels, test_data, test_labels, _ = LoadDataset(DATASET)
vectorizer = CountVectorizer(lowercase=False, binary=True)
train_vecs = vectorizer.fit_transform(train_data)
test_vecs  = vectorizer.transform(test_data)
print(f"  Train: {train_vecs.shape}  Test: {test_vecs.shape}")

# ── LIME global setup ─────────────────────────────────────────────────────────
rho       = 25
kernel_fn = lambda d: np.sqrt(np.exp(-(d ** 2) / rho ** 2))
rand_exp  = exp_mod.RandomExplainer()

trust_fn     = lambda prev, curr: (prev > 0.5 and curr > 0.5) or (prev <= 0.5 and curr <= 0.5)
trust_fn_all = lambda exp_, unt: len([x[0] for x in exp_ if x[0] in unt]) == 0

# ── Results containers ────────────────────────────────────────────────────────
classification_results = []
trusting_results       = {}

# ── Main loop over models ─────────────────────────────────────────────────────
for model_key in MODEL_KEYS:
    print(f"\n{'='*60}")
    print(f"  Model: {MODEL_LABELS[model_key]}")
    print(f"{'='*60}")
    model = get_model(model_key)

    # --- Choose vectorizer (KNN uses reduced vocab for speed) ----------------
    if model_key == "neighbors":
        m_train_vecs = knn_vectorizer.fit_transform(train_data)
        m_test_vecs  = knn_vectorizer.transform(test_data)
    else:
        m_train_vecs = train_vecs
        m_test_vecs  = test_vecs

    # --- Classification metrics -----------------------------------------------
    t0 = time.perf_counter()
    model.fit(m_train_vecs, train_labels)
    train_time = time.perf_counter() - t0

    test_preds = model.predict(m_test_vecs)
    acc  = accuracy_score(test_labels, test_preds)
    f1   = f1_score(test_labels, test_preds, zero_division=0)
    prec = precision_score(test_labels, test_preds, zero_division=0)
    classification_results.append({
        "model": model_key, "label": MODEL_LABELS[model_key],
        "accuracy": round(float(acc), 4), "f1": round(float(f1), 4),
        "precision": round(float(prec), 4),
        "train_time_seconds": round(float(train_time), 4),
    })
    print(f"  Acc={acc:.4f}  F1={f1:.4f}  Prec={prec:.4f}  Time={train_time:.3f}s")

    # Confusion matrix figure
    cm = confusion_matrix(test_labels, test_preds)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(
        ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(MODEL_LABELS[model_key])
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"confusion_{model_key}.png", dpi=150)
    plt.close(fig)

    # --- Per-model LIME explainer (adjust samples for slow models) -----------
    n_samples = LIME_SAMPLES_OVERRIDE.get(model_key, NUM_SAMPLES_LIME)
    lime_exp_m = exp_mod.GeneralizedLocalExplainer(
        kernel_fn, exp_mod.data_labels_distances_mapping_text,
        num_samples=n_samples, return_mean=True, verbose=False, return_mapped=True)

    # --- Parzen window for this model ----------------------------------------
    parzen = pz.ParzenWindowClassifier()
    rng_pz  = np.random.RandomState(SEED)
    pz_size = min(200, m_train_vecs.shape[0])
    pz_idx  = rng_pz.choice(m_train_vecs.shape[0], pz_size, replace=False)
    pz_vecs = m_train_vecs[pz_idx]
    pz_preds = model.predict(pz_vecs)
    parzen.fit(pz_vecs, pz_preds)
    parzen.sigma = PARZEN_SIGMAS[model_key]

    # --- Pre-compute explanations on eval subset -----------------------------
    eval_size  = min(MAX_EXPLAIN_OVERRIDE.get(model_key, MAX_EXPLAIN), m_test_vecs.shape[0])
    eval_vecs  = m_test_vecs[:eval_size]
    preds_eval = model.predict(eval_vecs)
    probas_eval = model.predict_proba(eval_vecs)[:, 1]

    all_exps = {n: [] for n in EXPLAINER_NAMES}
    print(f"  Computing explanations ({eval_size} instances, {n_samples} LIME samples) …")
    for i in range(eval_size):
        if (i + 1) % 5 == 0:
            print(f"    {i + 1}/{eval_size}")
        # LIME
        e, m = lime_exp_m.explain_instance(eval_vecs[i], 1, model.predict_proba, NUM_FEATURES)
        all_exps["LIME"].append((e, m))
        # Parzen
        ep = parzen.explain_instance(eval_vecs[i], 1, model.predict_proba, NUM_FEATURES, None)
        mp = parzen.predict_proba(eval_vecs[i])[1]
        all_exps["parzen"].append((ep, mp))
        # Random
        er = rand_exp.explain_instance(eval_vecs[i], 1, None, NUM_FEATURES, None)
        all_exps["random"].append(er)
        # Greedy
        eg = exp_mod.explain_greedy_martens(eval_vecs[i], preds_eval[i],
                                             model.predict_proba, NUM_FEATURES)
        all_exps["greedy"].append(eg)

    # --- Data-trusting rounds ------------------------------------------------
    all_feat_idx   = list(range(m_train_vecs.shape[1]))
    num_unt        = int(m_train_vecs.shape[1] * PERCENT_UNTRUSTWORTHY)
    prec_runs = {n: [] for n in EXPLAINER_NAMES}
    rec_runs  = {n: [] for n in EXPLAINER_NAMES}
    f1_runs   = {n: [] for n in EXPLAINER_NAMES}

    for round_i in range(NUM_ROUNDS):
        rng = np.random.RandomState(SEED + round_i)
        unt_set = set(rng.choice(all_feat_idx, num_unt, replace=False))

        t = sp.sparse.lil_matrix(eval_vecs.copy())
        t[:, list(unt_set)] = 0
        t = sp.sparse.csr_matrix(t)
        shouldnt_trust = set(
            np.argwhere(model.predict(t) != model.predict(eval_vecs)).flatten())

        trust   = {n: set() for n in EXPLAINER_NAMES}
        mistrust = {n: set() for n in EXPLAINER_NAMES}

        for i in range(eval_size):
            # LIME
            e, m = all_exps["LIME"][i]
            prev2 = sum(x[1] for x in e) + m
            tot   = prev2 - sum(x[1] for x in e if x[0] in unt_set)
            (trust["LIME"] if trust_fn(tot, probas_eval[i]) else mistrust["LIME"]).add(i)
            # Parzen
            ep, mp = all_exps["parzen"][i]
            tot_p  = mp - sum(x[1] for x in ep if x[0] in unt_set)
            (trust["parzen"] if trust_fn(tot_p, mp) else mistrust["parzen"]).add(i)
            # Random
            (trust["random"] if trust_fn_all(all_exps["random"][i], unt_set)
             else mistrust["random"]).add(i)
            # Greedy
            (trust["greedy"] if trust_fn_all(all_exps["greedy"][i], unt_set)
             else mistrust["greedy"]).add(i)

        for n in EXPLAINER_NAMES:
            tp = len(trust[n] - shouldnt_trust)
            fp = len(trust[n] & shouldnt_trust)
            fn = len(mistrust[n] - shouldnt_trust)
            p_den = float(tp + fp); r_den = float(tp + fn)
            p = tp / p_den if p_den > 0 else 0.0
            r = tp / r_den if r_den > 0 else 0.0
            f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            prec_runs[n].append(p); rec_runs[n].append(r); f1_runs[n].append(f)

    trusting_results[model_key] = {
        "label": MODEL_LABELS[model_key],
        "precision": {n: {"mean": round(float(np.mean(prec_runs[n])), 4),
                          "std":  round(float(np.std(prec_runs[n])),  4)}
                      for n in EXPLAINER_NAMES},
        "recall":    {n: {"mean": round(float(np.mean(rec_runs[n])),  4),
                          "std":  round(float(np.std(rec_runs[n])),   4)}
                      for n in EXPLAINER_NAMES},
        "f1":        {n: {"mean": round(float(np.mean(f1_runs[n])),   4),
                          "std":  round(float(np.std(f1_runs[n])),    4)}
                      for n in EXPLAINER_NAMES},
    }
    for n in EXPLAINER_NAMES:
        print(f"  [{n:6s}] P={np.mean(prec_runs[n]):.3f}  "
              f"R={np.mean(rec_runs[n]):.3f}  F1={np.mean(f1_runs[n]):.3f}")

# ── Save JSON ─────────────────────────────────────────────────────────────────
summary = {
    "dataset": DATASET, "num_features": NUM_FEATURES,
    "num_rounds": NUM_ROUNDS, "percent_untrustworthy": PERCENT_UNTRUSTWORTHY,
    "max_explain_examples": MAX_EXPLAIN,
    "classification": classification_results,
    "data_trusting": trusting_results,
}
with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as fh:
    json.dump(summary, fh, indent=2)
print("\nSaved results.json")

# ── Plot 1: Classification metrics ────────────────────────────────────────────
labels = [MODEL_LABELS[k] for k in MODEL_KEYS]
x = np.arange(len(labels)); w = 0.25
fig, ax = plt.subplots(figsize=(11, 5))
ax.bar(x - w, [r["accuracy"]  for r in classification_results], w, label="Accuracy",  color="#2E86AB")
ax.bar(x,     [r["precision"] for r in classification_results], w, label="Precision", color="#F18F01")
ax.bar(x + w, [r["f1"]        for r in classification_results], w, label="F1",        color="#C73E1D")
for i, r in enumerate(classification_results):
    for dx, key, col in [(-w,"accuracy","#2E86AB"),(0,"precision","#F18F01"),(w,"f1","#C73E1D")]:
        ax.text(x[i] + dx, r[key] + 0.02, f"{r[key]:.2f}", ha="center", fontsize=7)
ax.set_ylim(0, 1.15); ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha="right")
ax.set_ylabel("Score"); ax.set_title("Option B – Classification Metrics (Religion Dataset)")
ax.legend(); fig.tight_layout()
fig.savefig(OUTPUT_DIR / "classification_metrics.png", dpi=150); plt.close(fig)

# ── Plot 2: Training time ─────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(labels, [r["train_time_seconds"] for r in classification_results], color="#6B8E23")
for i, r in enumerate(classification_results):
    ax.text(i, r["train_time_seconds"] + 0.001, f"{r['train_time_seconds']:.3f}s",
            ha="center", fontsize=8)
ax.set_ylabel("Seconds"); ax.set_title("Option B – Training Time")
ax.tick_params(axis="x", rotation=15); fig.tight_layout()
fig.savefig(OUTPUT_DIR / "training_time.png", dpi=150); plt.close(fig)

# ── Plot 3: Data-trusting metrics (grouped bars, per model) ───────────────────
for metric in ["precision", "recall", "f1"]:
    fig, axes = plt.subplots(1, len(MODEL_KEYS), figsize=(4 * len(MODEL_KEYS), 4), sharey=True)
    for ax, mk in zip(axes, MODEL_KEYS):
        data  = trusting_results[mk][metric]
        means = [data[n]["mean"] for n in EXPLAINER_NAMES]
        stds  = [data[n]["std"]  for n in EXPLAINER_NAMES]
        bars  = ax.bar(EXPLAINER_NAMES, means, yerr=stds, capsize=4,
                       color=[PALETTE[n] for n in EXPLAINER_NAMES])
        ax.set_ylim(0, 1.2); ax.set_title(MODEL_LABELS[mk], fontsize=9)
        ax.set_xlabel("Explainer", fontsize=8)
        ax.tick_params(axis="x", rotation=20, labelsize=7)
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.03,
                    f"{m:.2f}", ha="center", fontsize=7)
    axes[0].set_ylabel(metric.capitalize())
    fig.suptitle(f"Option B – Data Trusting {metric.capitalize()}", fontsize=12)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"trusting_{metric}.png", dpi=150); plt.close(fig)

print("All plots saved.")
print(f"\nResults directory: {OUTPUT_DIR}")
