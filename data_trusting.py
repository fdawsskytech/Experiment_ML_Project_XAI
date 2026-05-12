import sys
import copy
import os
import numpy as np
import scipy as sp
import json
import random
import sklearn
from sklearn import ensemble
from sklearn import svm
from sklearn import tree
from sklearn import neighbors
import pickle
import explainers
import parzen_windows
import embedding_forest
from sklearn.model_selection import cross_val_predict
from load_datasets import *
import argparse
import collections

"""تجربة Data Trusting (Section 5.3).

نقيّم هل المفسر يساعد على اكتشاف القرارات غير الموثوقة
عند إخفاء نسبة من Features وقياس أثر ذلك على التنبؤات.
"""


def set_global_seed(seed):
  # تثبيت العشوائية لضمان إمكانية إعادة النتائج.
  random.seed(seed)
  np.random.seed(seed)


def balance_binary_split(data, labels, seed):
  labels = np.array(labels)
  unique = np.unique(labels)
  if len(unique) != 2:
    return data, labels
  rng = np.random.RandomState(seed)
  idx0 = np.where(labels == unique[0])[0]
  idx1 = np.where(labels == unique[1])[0]
  keep = min(len(idx0), len(idx1))
  if keep == 0:
    return data, labels
  pick0 = rng.choice(idx0, keep, replace=False)
  pick1 = rng.choice(idx1, keep, replace=False)
  picked = np.concatenate([pick0, pick1])
  rng.shuffle(picked)
  balanced_data = [data[i] for i in picked]
  balanced_labels = labels[picked]
  return balanced_data, balanced_labels


def augment_text_data(data, labels, factor, drop_prob, seed):
  if factor <= 0:
    return data, labels
  rng = np.random.RandomState(seed)
  augmented_data = list(data)
  augmented_labels = list(labels)
  for i, text in enumerate(data):
    tokens = text.split()
    if len(tokens) <= 3:
      continue
    for _ in range(factor):
      keep_mask = rng.rand(len(tokens)) > drop_prob
      if np.sum(keep_mask) == 0:
        keep_mask[rng.randint(0, len(tokens))] = True
      new_tokens = [tok for tok, keep in zip(tokens, keep_mask) if keep]
      augmented_data.append(' '.join(new_tokens))
      augmented_labels.append(labels[i])
  return augmented_data, np.array(augmented_labels)
    
def get_classifier(name, vectorizer, rf_estimators=1000):
  """إرجاع المصنف المطلوب حسب اسم الخوارزمية."""
  if name == 'logreg':
    return linear_model.LogisticRegression(fit_intercept=True)
  if name == 'random_forest':
    return ensemble.RandomForestClassifier(n_estimators=rf_estimators, random_state=1, max_depth=5, n_jobs=10)
  if name == 'svm':
    return svm.SVC(probability=True, kernel='rbf', C=10,gamma=0.001)
  if name == 'tree':
    return tree.DecisionTreeClassifier(random_state=1)
  if name == 'neighbors':
    return neighbors.KNeighborsClassifier()
  if name == 'embforest':
    return embedding_forest.EmbeddingForest(vectorizer)

def main():
  parser = argparse.ArgumentParser(description='Evaluate some explanations')
  parser.add_argument('--dataset', '-d', type=str, required=True,help='dataset name')
  parser.add_argument('--algorithm', '-a', type=str, required=True, help='algorithm_name')
  parser.add_argument('--num_features', '-k', type=int, required=True, help='num features')
  parser.add_argument('--percent_untrustworthy',  '-u', type=float, required=True, help='percentage of untrustworthy features. like 0.1')
  parser.add_argument('--num_rounds', '-r', type=int, required=True, help='num rounds')
  parser.add_argument('--max_examples', '-m', type=int, required=False, default=None, help='max number of test examples to explain')
  parser.add_argument('--num_samples', '-s', type=int, required=False, default=20000, help='num perturbation samples for LIME')
  parser.add_argument('--rf_estimators', type=int, required=False, default=1000, help='number of trees for random_forest algorithm')
  parser.add_argument('--num_runs', type=int, required=False, default=5, help='number of repeated experiment runs')
  parser.add_argument('--seed', type=int, required=False, default=1, help='base random seed')
  parser.add_argument('--log_every', type=int, required=False, default=10, help='log every N evaluated examples')
  parser.add_argument('--balance_classes', action='store_true', help='balance train/test splits to same class counts')
  parser.add_argument('--augment_train_factor', type=int, required=False, default=0, help='simple text augmentation copies per train sample')
  parser.add_argument('--augment_drop_prob', type=float, required=False, default=0.1, help='token-drop probability for augmentation')
  parser.add_argument('--json_out', type=str, required=False, default=None, help='optional json path for run-level and aggregate metrics')
  args = parser.parse_args()
  dataset = args.dataset
  explainer_names = ['LIME', 'random', 'greedy', 'parzen']
  run_summaries = []

  for run_idx in range(args.num_runs):
    run_seed = args.seed + run_idx
    print('\n=== Run', run_idx + 1, '/', args.num_runs, '(seed=', run_seed, ') ===')
    set_global_seed(run_seed)

    train_data, train_labels, test_data, test_labels, class_names = LoadDataset(dataset)
    if args.balance_classes:
      train_data, train_labels = balance_binary_split(train_data, train_labels, run_seed)
      test_data, test_labels = balance_binary_split(test_data, test_labels, run_seed + 11)
    if args.augment_train_factor > 0:
      train_data, train_labels = augment_text_data(
          train_data,
          train_labels,
          args.augment_train_factor,
          args.augment_drop_prob,
+          run_seed + 101
      )

    vectorizer = CountVectorizer(lowercase=False, binary=True)
    train_vectors = vectorizer.fit_transform(train_data)
    test_vectors = vectorizer.transform(test_data)

    # إنشاء النموذج وتدريبه على البيانات المحوّلة.
    classifier = get_classifier(args.algorithm, vectorizer, rf_estimators=args.rf_estimators)
    classifier.fit(train_vectors, train_labels)

    # اختيار مجموعة Features غير موثوقة في كل جولة اختبار.
    untrustworthy_rounds = []
    all_features = range(train_vectors.shape[1])
    num_untrustworthy = int(train_vectors.shape[1] * args.percent_untrustworthy)
    for _ in range(args.num_rounds):
      untrustworthy_rounds.append(np.random.choice(all_features, num_untrustworthy, replace=False))

    rho = 25
    kernel = lambda d: np.sqrt(np.exp(-(d**2) / rho ** 2))
    # مُفسر LIME المحلي.
    LIME = explainers.GeneralizedLocalExplainer(kernel, explainers.data_labels_distances_mapping_text, num_samples=args.num_samples, return_mean=True, verbose=False, return_mapped=True)

    # مُفسر Parzen المحلي مع ضبط sigma حسب dataset/model.
    parzen = parzen_windows.ParzenWindowClassifier()
    cv_preds = cross_val_predict(classifier, train_vectors, train_labels, cv=5)
    parzen.fit(train_vectors, cv_preds)
    sigmas = {'multi_polarity_electronics': {'neighbors': 0.75, 'svm': 10.0, 'tree': 0.5,
    'logreg': 0.5, 'random_forest': 0.5, 'embforest': 0.75},
    'multi_polarity_kitchen': {'neighbors': 1.0, 'svm': 6.0, 'tree': 0.75,
    'logreg': 0.25, 'random_forest': 6.0, 'embforest': 1.0},
    'multi_polarity_dvd': {'neighbors': 0.5, 'svm': 0.75, 'tree': 8.0, 'logreg':
    0.75, 'random_forest': 0.5, 'embforest': 5.0}, 'multi_polarity_books':
    {'neighbors': 0.5, 'svm': 7.0, 'tree': 2.0, 'logreg': 1.0, 'random_forest':
    1.0, 'embforest': 3.0},
    'religion': {'neighbors': 1.0, 'svm': 1.0, 'tree': 1.0, 'logreg': 1.0,
    'random_forest': 1.0, 'embforest': 1.0}}
    parzen.sigma = sigmas[dataset][args.algorithm]

    random_explainer = explainers.RandomExplainer()
    exps = {}
    for expl in explainer_names:
      exps[expl] = []

    eval_size = test_vectors.shape[0] if args.max_examples is None else min(args.max_examples, test_vectors.shape[0])
    eval_vectors = test_vectors[:eval_size]
    predictions = classifier.predict(eval_vectors)
    predict_probas = classifier.predict_proba(eval_vectors)[:,1]
    for i in range(eval_vectors.shape[0]):
      if args.log_every > 0 and (i + 1) % args.log_every == 0:
        print('  explained', i + 1, 'instances')
      # توليد تفسير لكل طريقة حتى نقارنها على نفس الأمثلة.
      exp, mean = LIME.explain_instance(eval_vectors[i], 1, classifier.predict_proba, args.num_features)
      exps['LIME'].append((exp, mean))
      exp = parzen.explain_instance(eval_vectors[i], 1, classifier.predict_proba, args.num_features, None)
      mean = parzen.predict_proba(eval_vectors[i])[1]
      exps['parzen'].append((exp, mean))

      exp = random_explainer.explain_instance(eval_vectors[i], 1, None, args.num_features, None)
      exps['random'].append(exp)

      exp = explainers.explain_greedy_martens(eval_vectors[i], predictions[i], classifier.predict_proba, args.num_features)
      exps['greedy'].append(exp)

    precision = {}
    recall = {}
    f1 = {}
    for name in explainer_names:
      precision[name] = []
      recall[name] = []
      f1[name] = []
    flipped_preds_size = []
    for untrustworthy in untrustworthy_rounds:
      # نخفي الميزات غير الموثوقة ونحسب أي التنبؤات انقلبت.
      t = eval_vectors.copy()
      t[:, untrustworthy] = 0
      mistrust_idx = np.argwhere(classifier.predict(t) != classifier.predict(eval_vectors)).flatten()
      shouldnt_trust = set(mistrust_idx)
      flipped_preds_size.append(len(shouldnt_trust))
      mistrust = collections.defaultdict(lambda:set())
      trust = collections.defaultdict(lambda: set())
      trust_fn = lambda prev, curr: (prev > 0.5 and curr > 0.5) or (prev <= 0.5 and curr <= 0.5)
      trust_fn_all = lambda exp, unt: len([x[0] for x in exp if x[0] in unt]) == 0
      for i in range(eval_vectors.shape[0]):
        # إذا تغير القرار بعد حذف الميزات المشبوهة، نعد المثال "لا ينبغي الوثوق به".
        exp, mean = exps['LIME'][i]
        prev_tot = predict_probas[i]
        prev_tot2 = sum([x[1] for x in exp]) + mean
        tot = prev_tot2 - sum([x[1] for x in exp if x[0] in untrustworthy])
        trust['LIME'].add(i) if trust_fn(tot, prev_tot) else mistrust['LIME'].add(i)

        exp, mean = exps['parzen'][i]
        prev_tot = mean
        tot = mean - sum([x[1] for x in exp if x[0] in untrustworthy])
        trust['parzen'].add(i) if trust_fn(tot, prev_tot) else mistrust['parzen'].add(i)
        exp = exps['random'][i]
        trust['random'].add(i) if trust_fn_all(exp, untrustworthy) else mistrust['random'].add(i)

        exp = exps['greedy'][i]
        trust['greedy'].add(i) if trust_fn_all(exp, untrustworthy) else mistrust['greedy'].add(i)

      for expl in explainer_names:
        # حساب Precision / Recall / F1 لكل مفسر في هذه الجولة.
        false_positives = set(trust[expl]).intersection(shouldnt_trust)
        true_positives = set(trust[expl]).difference(shouldnt_trust)
        false_negatives = set(mistrust[expl]).difference(shouldnt_trust)

        prec_den = float(len(true_positives) + len(false_positives))
        rec_den = float(len(true_positives) + len(false_negatives))
        prec = len(true_positives) / prec_den if prec_den > 0 else 0
        rec = float(len(true_positives)) / rec_den if rec_den > 0 else 0
        precision[expl].append(prec)
        recall[expl].append(rec)
        f1z = 2 * (prec * rec) / (prec + rec) if (prec and rec) else 0
        f1[expl].append(f1z)

    run_summary = {
        'run': run_idx + 1,
        'seed': run_seed,
        'flipped_mean': float(np.mean(flipped_preds_size)),
        'flipped_std': float(np.std(flipped_preds_size)),
        'precision': {expl: float(np.mean(precision[expl])) for expl in explainer_names},
        'recall': {expl: float(np.mean(recall[expl])) for expl in explainer_names},
        'f1': {expl: float(np.mean(f1[expl])) for expl in explainer_names}
    }
    run_summaries.append(run_summary)
    print('Run flipped predictions:', run_summary['flipped_mean'], '+-', run_summary['flipped_std'])

  print('\n=== Aggregate over runs ===')
  flipped_per_run = [x['flipped_mean'] for x in run_summaries]
  print('Average number of flipped predictions:', np.mean(flipped_per_run), '+-', np.std(flipped_per_run))
  for metric_name in ['precision', 'recall', 'f1']:
    print(metric_name.capitalize() + ':')
    for expl in explainer_names:
      vals = [x[metric_name][expl] for x in run_summaries]
      lime_vals = [x[metric_name]['LIME'] for x in run_summaries]
      pvalue = sp.stats.ttest_ind(vals, lime_vals)[1].round(4) if len(vals) > 1 else np.nan
      print(expl, np.mean(vals), '+-', np.std(vals), 'pvalue', pvalue)
    print()

  if args.json_out:
    # حفظ النتائج التفصيلية لكل Run بصيغة JSON لسهولة التحليل لاحقًا.
    aggregate = {
        'dataset': dataset,
        'algorithm': args.algorithm,
        'num_runs': args.num_runs,
        'seed': args.seed,
        'num_rounds': args.num_rounds,
        'num_samples': args.num_samples,
        'num_features': args.num_features,
        'run_summaries': run_summaries
    }
    with open(args.json_out, 'w', encoding='utf-8') as f:
      json.dump(aggregate, f, indent=2)
    print('Saved metrics to', args.json_out)
if __name__ == "__main__":
    main()
