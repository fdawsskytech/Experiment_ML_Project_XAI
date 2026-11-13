"""
run_all_experiments.py
======================
Runs ALL experiments from the LIME paper (religion dataset) + Option B.
Sections covered:
  5.2  – Explanation quality (evaluate_explanations.py)
  5.3  – Data trusting        (data_trusting.py)
  5.4  – Comparing classifiers (generate + compare)
  Opt B – Model comparison     (option_b_model_comparison.py)

Outputs land in  results/نتائج/{logs, raw_json, figures}/
"""

import subprocess
import sys
import os
import json
import time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PY = sys.executable
ROOT = Path(__file__).resolve().parent
OUT  = ROOT / "results" / "نتائج"
LOGS = OUT / "logs"
JSON_DIR = OUT / "raw_json"
FIG_DIR  = OUT / "figures"
COMPARE_OUT = ROOT / "out_comparing"

for d in [LOGS, JSON_DIR, FIG_DIR, COMPARE_OUT]:
    d.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────
def run(label, cmd, log_file):
    """Run cmd, tee stdout/stderr to log_file, return elapsed seconds."""
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as lf:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", cwd=str(ROOT),
            env={**os.environ, "PYTHONIOENCODING": "utf-8"}
        )
        lf.write(proc.stdout)
    elapsed = time.perf_counter() - t0
    print(proc.stdout[-2000:] if len(proc.stdout) > 2000 else proc.stdout)
    print(f"[done in {elapsed:.1f}s]")
    return elapsed


# ─────────────────────────────────────────────────────────
# Section 5.2 – Explanation Quality
# ─────────────────────────────────────────────────────────
ALGOS_52  = ["l1logreg", "tree"]
EXPLAINERS = ["lime", "parzen", "greedy", "random"]

def run_section_52():
    results = {}
    for alg in ALGOS_52:
        results[alg] = {}
        for exp in EXPLAINERS:
            key = f"{alg}_{exp}"
            jout = str(JSON_DIR / f"sec52_{key}.json")
            cmd = [PY, "evaluate_explanations.py",
                   "-d", "religion", "-a", alg, "-e", exp,
                   "-k", "10", "--num_runs", "3", "--max_examples", "60",
                   "--json_out", jout]
            elapsed = run(f"5.2 | alg={alg}  explainer={exp}", cmd,
                          LOGS / f"sec52_{key}.log")
            if Path(jout).exists():
                with open(jout) as f:
                    data = json.load(f)
                results[alg][exp] = {"mean": data["mean"], "std": data["std"],
                                     "time_s": round(elapsed, 1)}
    with open(JSON_DIR / "sec52_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ─────────────────────────────────────────────────────────
# Section 5.3 – Data Trusting
# ─────────────────────────────────────────────────────────
ALGOS_53 = ["logreg", "random_forest", "svm", "tree"]

def run_section_53():
    results = {}
    for alg in ALGOS_53:
        jout = str(JSON_DIR / f"sec53_{alg}.json")
        cmd = [PY, "data_trusting.py",
               "-d", "religion", "-a", alg,
               "-k", "10", "-u", "0.25", "-r", "10",
               "--num_runs", "3", "--max_examples", "60",
               "--json_out", jout]
        elapsed = run(f"5.3 | alg={alg}", cmd, LOGS / f"sec53_{alg}.log")
        if Path(jout).exists():
            with open(jout) as f:
                data = json.load(f)
            agg = {}
            for metric in ["precision", "recall", "f1"]:
                agg[metric] = {}
                for expl in ["LIME", "random", "greedy", "parzen"]:
                    vals = [r[metric][expl] for r in data["run_summaries"]]
                    agg[metric][expl] = {"mean": round(float(np.mean(vals)), 4),
                                         "std":  round(float(np.std(vals)),  4)}
            results[alg] = {"aggregate": agg, "time_s": round(elapsed, 1)}
    with open(JSON_DIR / "sec53_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ─────────────────────────────────────────────────────────
# Section 5.4 – Comparing Classifiers
# ─────────────────────────────────────────────────────────
def run_section_54():
    results = {}
    # Generate pickle data (1 round to keep it fast)
    cmd_gen = [PY, "generate_data_for_compare_classifiers.py",
               "-d", "religion", "-o", str(COMPARE_OUT),
               "-k", "10", "-r", "1"]
    elapsed = run("5.4 | generate data", cmd_gen, LOGS / "sec54_generate.log")

    # Compare with submodular pick
    for pick in ["submodular", "random"]:
        cmd_cmp = [PY, "compare_classifiers.py",
                   "-d", "religion", "-o", str(COMPARE_OUT),
                   "-k", "10", "-n", "10", "-p", pick, "-r", "5"]
        log_path = LOGS / f"sec54_compare_{pick}.log"
        elapsed2 = run(f"5.4 | compare pick={pick}", cmd_cmp, log_path)
        # Parse last 'Mean accuracy' block
        with open(log_path, encoding="utf-8") as f:
            text = f.read()
        block = {}
        in_block = False
        for line in text.splitlines():
            if "Mean accuracy" in line:
                in_block = True
                continue
            if in_block and line.strip():
                parts = line.strip().split()
                if len(parts) == 2:
                    block[parts[0]] = float(parts[1])
        results[pick] = block
    with open(JSON_DIR / "sec54_summary.json", "w") as f:
        json.dump(results, f, indent=2)
    return results


# ─────────────────────────────────────────────────────────
# Option B – Model Comparison
# ─────────────────────────────────────────────────────────
def run_option_b():
    cmd = [PY, "option_b_model_comparison.py"]
    elapsed = run("Option B | Model Comparison", cmd, LOGS / "option_b.log")
    src = ROOT / "results" / "option_b_religion" / "summary_metrics.json"
    if src.exists():
        with open(src) as f:
            data = json.load(f)
        return data
    return {}


# ─────────────────────────────────────────────────────────
# Plotting helpers
# ─────────────────────────────────────────────────────────
COLORS = {"lime": "#2E86AB", "parzen": "#F18F01", "greedy": "#C73E1D", "random": "#6B4226",
          "LIME": "#2E86AB", "parzen": "#F18F01", "greedy": "#C73E1D", "random": "#6B4226"}

def plot_section_52(results):
    """Bar chart of mean explanation recall per algorithm × explainer."""
    for alg in ALGOS_52:
        if alg not in results:
            continue
        exps = list(results[alg].keys())
        means = [results[alg][e]["mean"] for e in exps]
        stds  = [results[alg][e]["std"]  for e in exps]
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(exps, means, yerr=stds, capsize=5,
                      color=["#2E86AB", "#F18F01", "#C73E1D", "#6B4226"])
        ax.set_ylim(0, 1.1)
        ax.set_ylabel("Recall (fraction of true features recovered)")
        ax.set_title(f"Section 5.2 – Explanation Recall | classifier={alg}")
        for bar, m in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                    f"{m:.2f}", ha="center", fontsize=9)
        fig.tight_layout()
        path = FIG_DIR / f"sec52_{alg}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


def plot_section_53(results):
    """Grouped bar chart of P/R/F1 per metric per explainer per algorithm."""
    explainers_53 = ["LIME", "parzen", "greedy", "random"]
    palette = {"LIME": "#2E86AB", "parzen": "#F18F01", "greedy": "#C73E1D", "random": "#888888"}
    for metric in ["precision", "recall", "f1"]:
        fig, axes = plt.subplots(1, len(results), figsize=(4*len(results), 4), sharey=True)
        if len(results) == 1:
            axes = [axes]
        for ax, (alg, data) in zip(axes, results.items()):
            agg = data.get("aggregate", {}).get(metric, {})
            means = [agg.get(e, {}).get("mean", 0) for e in explainers_53]
            stds  = [agg.get(e, {}).get("std",  0) for e in explainers_53]
            bars = ax.bar(explainers_53, means, yerr=stds, capsize=5,
                          color=[palette[e] for e in explainers_53])
            ax.set_ylim(0, 1.15)
            ax.set_title(alg)
            ax.set_xlabel("Explainer")
            if ax is axes[0]:
                ax.set_ylabel(metric.capitalize())
            for bar, m in zip(bars, means):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f"{m:.2f}", ha="center", fontsize=7)
        fig.suptitle(f"Section 5.3 – Data Trusting | {metric.capitalize()}", fontsize=12)
        fig.tight_layout()
        path = FIG_DIR / f"sec53_{metric}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


def plot_section_54(results):
    """Bar chart of classifier-picking accuracy per explainer."""
    for pick, block in results.items():
        if not block:
            continue
        labels = list(block.keys())
        vals   = [block[k] for k in labels]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(labels, vals, color="#2E86AB")
        ax.set_ylim(0, 1.15)
        ax.set_ylabel("Accuracy (choosing better classifier)")
        ax.set_title(f"Section 5.4 – Classifier Picking | pick={pick}")
        for i, v in enumerate(vals):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=9)
        fig.tight_layout()
        path = FIG_DIR / f"sec54_{pick}.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"  Saved {path}")


def copy_option_b_figures():
    """Copy Option-B figures from their output dir to our figures dir."""
    import shutil
    src_dir = ROOT / "results" / "option_b_religion"
    for png in src_dir.glob("*.png"):
        dst = FIG_DIR / f"optB_{png.name}"
        shutil.copy2(png, dst)
        print(f"  Copied {dst.name}")


# ─────────────────────────────────────────────────────────
# Main entry point
# ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  LIME Experiments – Full Run")
    print("="*60)

    t_total = time.perf_counter()

    print("\n>>> Section 5.2: Explanation Quality")
    r52 = run_section_52()
    plot_section_52(r52)

    print("\n>>> Section 5.3: Data Trusting")
    r53 = run_section_53()
    plot_section_53(r53)

    print("\n>>> Section 5.4: Comparing Classifiers")
    r54 = run_section_54()
    plot_section_54(r54)

    print("\n>>> Option B: Model Comparison")
    rb  = run_option_b()
    copy_option_b_figures()

    total_mins = (time.perf_counter() - t_total) / 60
    print(f"\n{'='*60}")
    print(f"  All experiments done in {total_mins:.1f} min")
    print(f"  Results  → {OUT}")
    print(f"{'='*60}")

