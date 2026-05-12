import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn import ensemble
from sklearn import linear_model
from sklearn import svm
from sklearn import tree
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
)

from load_datasets import LoadDataset


OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "option_b_religion"


def build_models():
    return {
        "logreg": linear_model.LogisticRegression(max_iter=2000, random_state=1),
        "svm_rbf": svm.SVC(probability=True, kernel="rbf", C=10, gamma=0.001, random_state=1),
        "tree": tree.DecisionTreeClassifier(random_state=1, max_depth=None),
        "random_forest": ensemble.RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            random_state=1,
            n_jobs=-1,
        ),
    }


def build_vectorizers():
    return {
        "binary_bow": CountVectorizer(lowercase=False, binary=True),
        "tfidf": TfidfVectorizer(lowercase=False, ngram_range=(1, 2), min_df=2),
    }


def plot_confusion_matrix(y_true, y_pred, model_name, vectorizer_name):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true,
        y_pred,
        display_labels=["atheism", "christianity"],
        cmap="Blues",
        ax=ax,
        colorbar=False,
    )
    ax.set_title(f"{model_name} | {vectorizer_name}")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"confusion_{model_name}_{vectorizer_name}.png", dpi=160)
    plt.close(fig)


def plot_metric_bars(results):
    labels = [f"{row['model']}\n{row['vectorizer']}" for row in results]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width, [row["accuracy"] for row in results], width=width, label="Accuracy", color="#2E86AB")
    ax.bar(x, [row["precision"] for row in results], width=width, label="Precision", color="#F18F01")
    ax.bar(x + width, [row["f1"] for row in results], width=width, label="F1", color="#C73E1D")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Option B: Model Comparison on Religion Dataset")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "metrics_comparison.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(labels, [row["train_time_seconds"] for row in results], color="#6B8E23")
    ax.set_ylabel("Seconds")
    ax.set_title("Option B: Training Time")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "training_time_comparison.png", dpi=160)
    plt.close(fig)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_data, train_labels, test_data, test_labels, class_names = LoadDataset("religion")

    metadata = {
        "dataset": "religion",
        "class_names": class_names,
        "train_size": len(train_data),
        "test_size": len(test_data),
        "train_class_balance": {
            class_names[0]: int(np.sum(train_labels == 0)),
            class_names[1]: int(np.sum(train_labels == 1)),
        },
        "test_class_balance": {
            class_names[0]: int(np.sum(test_labels == 0)),
            class_names[1]: int(np.sum(test_labels == 1)),
        },
    }

    results = []
    for vectorizer_name, vectorizer in build_vectorizers().items():
        train_vectors = vectorizer.fit_transform(train_data)
        test_vectors = vectorizer.transform(test_data)

        for model_name, model in build_models().items():
            start = time.perf_counter()
            model.fit(train_vectors, train_labels)
            train_time = time.perf_counter() - start

            predictions = model.predict(test_vectors)
            result = {
                "model": model_name,
                "vectorizer": vectorizer_name,
                "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
                "precision": round(float(precision_score(test_labels, predictions, zero_division=0)), 4),
                "f1": round(float(f1_score(test_labels, predictions, zero_division=0)), 4),
                "train_time_seconds": round(float(train_time), 4),
                "confusion_matrix": confusion_matrix(test_labels, predictions).tolist(),
            }
            results.append(result)
            plot_confusion_matrix(test_labels, predictions, model_name, vectorizer_name)

    results.sort(key=lambda row: (-row["f1"], -row["accuracy"], row["train_time_seconds"]))
    plot_metric_bars(results)

    summary = {
        "metadata": metadata,
        "results": results,
        "best_by_f1": results[0],
        "fastest_model": min(results, key=lambda row: row["train_time_seconds"]),
    }

    with open(OUTPUT_DIR / "summary_metrics.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    with open(OUTPUT_DIR / "summary_metrics.csv", "w", encoding="utf-8") as handle:
        handle.write("model,vectorizer,accuracy,precision,f1,train_time_seconds\n")
        for row in results:
            handle.write(
                f"{row['model']},{row['vectorizer']},{row['accuracy']},{row['precision']},{row['f1']},{row['train_time_seconds']}\n"
            )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()