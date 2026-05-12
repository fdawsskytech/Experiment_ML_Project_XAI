"""Regenerate training_time.png with log-scale for readability."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

OUT = Path("results/option_b_extended")

labels = ["Random Forest\n(RF)", "LogReg L2\n(LR)", "K-NN\n(NN)", "SVM RBF"]
times  = [0.2864, 0.598, 0.0019, 27.863]
colors = ["#2E86AB", "#F18F01", "#C73E1D", "#888888"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Left: linear scale
ax = axes[0]
bars = ax.bar(labels, times, color=colors, edgecolor="black", linewidth=0.5)
for bar, t in zip(bars, times):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
            f"{t:.3f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax.set_ylabel("Training Time (seconds)", fontsize=11)
ax.set_title("Training Time — Linear Scale", fontsize=12)
ax.set_ylim(0, 33)
ax.tick_params(axis="x", labelsize=9)
ax.grid(axis="y", alpha=0.3, linestyle="--")

# Right: log scale
ax2 = axes[1]
bars2 = ax2.bar(labels, times, color=colors, edgecolor="black", linewidth=0.5)
for bar, t in zip(bars2, times):
    ax2.text(bar.get_x() + bar.get_width()/2, t * 1.4,
             f"{t:.3f}s", ha="center", va="bottom", fontsize=9, fontweight="bold")
ax2.set_yscale("log")
ax2.set_ylabel("Training Time (seconds, log scale)", fontsize=11)
ax2.set_title("Training Time — Log Scale", fontsize=12)
ax2.tick_params(axis="x", labelsize=9)
ax2.grid(axis="y", alpha=0.3, linestyle="--", which="both")
ax2.set_ylim(0.0005, 100)

fig.suptitle("Model Training Times (Religion Dataset)", fontsize=13, fontweight="bold")
fig.tight_layout()
fig.savefig(OUT / "training_time.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved updated training_time.png")
