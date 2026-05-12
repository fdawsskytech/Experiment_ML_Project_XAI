import json
from pathlib import Path

import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent

with open(BASE / 'summary_metrics.json', 'r', encoding='utf-8') as handle:
    data = json.load(handle)

plt.style.use('ggplot')

section_52 = data['section_5_2']
fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
for ax, algorithm in zip(axes, ['l1logreg', 'tree']):
    explainers = list(section_52[algorithm].keys())
    scores = [section_52[algorithm][name] for name in explainers]
    ax.bar(explainers, scores, color=['#2E86AB', '#F18F01', '#C73E1D', '#6B8E23'])
    ax.set_ylim(0, 1)
    ax.set_title(f'Section 5.2 - {algorithm}')
    ax.set_ylabel('Average test recall')
    ax.tick_params(axis='x', rotation=20)
fig.suptitle('Explanation Recovery on Religion Dataset')
fig.savefig(BASE / 'section_5_2_scores.png', dpi=160)
plt.close(fig)

section_53 = data['section_5_3']
metrics = ['precision', 'recall', 'f1']
algorithms = ['logreg', 'svm', 'tree']
for metric in metrics:
    fig, axes = plt.subplots(1, len(algorithms), figsize=(15, 4), constrained_layout=True)
    if len(algorithms) == 1:
        axes = [axes]
    for ax, algorithm in zip(axes, algorithms):
        metric_values = section_53[algorithm][metric]
        names = list(metric_values.keys())
        values = [metric_values[name] for name in names]
        ax.bar(names, values, color=['#2E86AB', '#F18F01', '#C73E1D', '#6B8E23'])
        ax.set_ylim(0, 1)
        ax.set_title(f'{algorithm} - {metric}')
        ax.tick_params(axis='x', rotation=20)
    fig.suptitle(f'Section 5.3 - {metric.upper()}')
    fig.savefig(BASE / f'section_5_3_{metric}.png', dpi=160)
    plt.close(fig)

section_54 = data['section_5_4']
fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
labels = list(section_54.keys())
values = [section_54[name] for name in labels]
ax.bar(labels, values, color=['#2E86AB', '#F18F01'])
ax.set_ylim(0, 1)
ax.set_title('Section 5.4 - Model Selection Accuracy')
ax.set_ylabel('Mean accuracy')
ax.tick_params(axis='x', rotation=15)
fig.savefig(BASE / 'section_5_4_scores.png', dpi=160)
plt.close(fig)
