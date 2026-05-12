import sys
import copy
sys.path.append('..')
import argparse
import random
import json
import explainers
import parzen_windows
import numpy as np
import pickle
import sklearn
import warnings
from sklearn.model_selection import cross_val_predict
from load_datasets import *
from sklearn.metrics import accuracy_score

warnings.filterwarnings('ignore', message="'penalty' was deprecated in version 1.8*")
warnings.filterwarnings('ignore', message='Inconsistent values: penalty=l1*')

"""تقييم جودة المفسرات (Section 5.2).

"""


def set_global_seed(seed):
  # توحيد العشوائية بين المكتبات لنتائج قابلة للتكرار.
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

def get_tree_explanation(tree, v):
  """استخراج Features التي مر بها المثال في مسار شجرة القرار."""
  t = tree.tree_
  nonzero = v.nonzero()[1]
  current = 0
  left_child = t.children_left[current]
  exp = set()
  while left_child != sklearn.tree._tree.TREE_LEAF:
    left_child = t.children_left[current]
    right_child = t.children_right[current]
    f = t.feature[current]
    if f in nonzero:
      exp.add(f)
    if v[0,f] < t.threshold[current]:
      current = left_child
    else:
      current = right_child
  return exp
class ExplanationEvaluator:
  def __init__(self, classifier_names=None):
    self.classifier_names = classifier_names
    if not self.classifier_names:
      self.classifier_names = ['l1logreg', 'tree']
    self.classifiers = {}
  def init_classifiers(self, dataset):
    # إنشاء وتدريب المصنفات المطلوبة لهذا dataset.
    self.classifiers[dataset] = {}
    for classifier in self.classifier_names:
      if classifier == 'l1logreg':
        # نجرب قيم C حتى نحصل على نموذج sparse بتفسيرات قصيرة نسبيًا.
        try_cs = np.arange(.1,0,-.01)
        for c in try_cs:
          self.classifiers[dataset]['l1logreg'] = linear_model.LogisticRegression(
              penalty='l1', fit_intercept=True, C=c, solver='liblinear', random_state=1
          )
          self.classifiers[dataset]['l1logreg'].fit(self.train_vectors[dataset], self.train_labels[dataset])
          active_features = set(np.flatnonzero(self.classifiers[dataset]['l1logreg'].coef_[0]))
          lengths = [
              len([f for f in self.train_vectors[dataset][i].nonzero()[1] if f in active_features])
              for i in range(self.train_vectors[dataset].shape[0])
          ]
          if np.max(lengths) <= 10:
            #print 'Logreg for ', dataset, ' has mean length',  np.mean(lengths), 'with C=', c
            #print 'And max length = ', np.max(lengths)
            break
      if classifier == 'tree':
        # تدريب شجرة القرار لاستخدامها في مقارنة جودة التفسير.
        self.classifiers[dataset]['tree'] = tree.DecisionTreeClassifier(random_state=1)
        self.classifiers[dataset]['tree'].fit(self.train_vectors[dataset], self.train_labels[dataset])
        lengths = [len(get_tree_explanation(self.classifiers[dataset]['tree'], self.train_vectors[dataset][i])) for i in range(self.train_vectors[dataset].shape[0])]
        #print 'Tree for ', dataset, ' has mean length',  np.mean(lengths)
  def load_datasets(self,
                    dataset_names,
                    balance_classes=False,
                    augment_factor=0,
                    augment_drop_prob=0.1,
                    seed=1):
            # تحميل البيانات مع خيارات موازنة الفئات وaugmentation البسيط للنص.
    self.train_data = {}
    self.train_labels = {}
    self.test_data = {}
    self.test_labels = {}
    for dataset in dataset_names:
      self.train_data[dataset], self.train_labels[dataset], self.test_data[dataset], self.test_labels[dataset], _ = LoadDataset(dataset)
      if balance_classes:
        self.train_data[dataset], self.train_labels[dataset] = balance_binary_split(self.train_data[dataset], self.train_labels[dataset], seed)
        self.test_data[dataset], self.test_labels[dataset] = balance_binary_split(self.test_data[dataset], self.test_labels[dataset], seed + 11)
      if augment_factor > 0:
        self.train_data[dataset], self.train_labels[dataset] = augment_text_data(
            self.train_data[dataset], self.train_labels[dataset], augment_factor, augment_drop_prob, seed + 101
        )
  def vectorize_and_train(self):
    # تحويل النص إلى Binary BoW ثم تدريب المصنفات.
    self.vectorizer = {}
    self.train_vectors = {}
    self.test_vectors = {}
    self.inverse_vocabulary = {}
    print('Vectorizing...', end=' ')
    for d in self.train_data:
      self.vectorizer[d] = CountVectorizer(lowercase=False, binary=True)
      self.train_vectors[d] = self.vectorizer[d].fit_transform(self.train_data[d])
      self.test_vectors[d] = self.vectorizer[d].transform(self.test_data[d])
      terms = np.array(list(self.vectorizer[d].vocabulary_.keys()))
      indices = np.array(list(self.vectorizer[d].vocabulary_.values()))
      self.inverse_vocabulary[d] = terms[np.argsort(indices)]
    print('Done')
    print('Training...')
    for d in self.train_data:
      print(d)
      self.init_classifiers(d)
    print('Done')
    print()
  def measure_explanation_hability(self, explain_fn, max_examples=None, num_features=10, log_every=10):
    """Asks for explanations for all predictions in the train and test set, with
    budget = size of explanation. Returns two maps (train_results,
    test_results), from dataset to classifier to list of recalls"""
    budget = num_features
    train_results = {}
    test_results = {}
    for d in self.train_data:
      train_results[d] = {}
      test_results[d] = {}
      print('Dataset:', d)
      for c in self.classifiers[d]:
        train_results[d][c] = []
        test_results[d][c] = []
        if c == 'l1logreg':
          c_features = self.classifiers[d][c].coef_.nonzero()[1]
        print('classifier:', c)
        for i in range(len(self.test_data[d])):
          # true_features تمثل الحقيقة الأرضية التي نقيس ضدها جودة التفسير.
          if c == 'l1logreg':
            true_features = set([x for x in self.test_vectors[d][i].nonzero()[1] if x in c_features])
          elif c == 'tree':
            true_features = get_tree_explanation(self.classifiers[d][c], self.test_vectors[d][i])
          if len(true_features) == 0:
            continue
          to_get = budget
          exp_features = set(map(lambda x:x[0],
          explain_fn(self.test_vectors[d][i], self.test_labels[d][i] ,self.classifiers[d][c], to_get, d)))
          # المقياس هنا Recall للتفسير: كم ميزة صحيحة استرجعها المفسر.
          test_results[d][c].append(float(len(true_features.intersection(exp_features))) / len(true_features))
          if log_every > 0 and (i + 1) % log_every == 0:
            print('  processed', i + 1, 'examples; current mean test score:', np.mean(test_results[d][c]).round(4))
          if max_examples and i >= max_examples:
            break
    return train_results, test_results

def main():
  parser = argparse.ArgumentParser(description='Evaluate some explanations')
  parser.add_argument('--dataset', '-d', type=str, required=True,help='dataset name')
  parser.add_argument('--algorithm', '-a', type=str, required=True, help='algorithm_name')
  parser.add_argument('--explainer', '-e', type=str, required=True, help='explainer name')
  parser.add_argument('--max_examples', '-m', type=int, required=False, default=None, help='max number of test examples to explain')
  parser.add_argument('--num_samples', '-s', type=int, required=False, default=30000, help='num perturbation samples for LIME')
  parser.add_argument('--num_features', '-k', type=int, required=False, default=10, help='number of features in explanation')
  parser.add_argument('--num_runs', '-r', type=int, required=False, default=5, help='number of repeated runs')
  parser.add_argument('--seed', type=int, required=False, default=1, help='base random seed')
  parser.add_argument('--log_every', type=int, required=False, default=10, help='log every N evaluated examples')
  parser.add_argument('--balance_classes', action='store_true', help='balance train/test splits to same class counts')
  parser.add_argument('--augment_train_factor', type=int, required=False, default=0, help='simple text augmentation copies per train sample')
  parser.add_argument('--augment_drop_prob', type=float, required=False, default=0.1, help='token-drop probability for augmentation')
  parser.add_argument('--json_out', type=str, required=False, default=None, help='optional json path for run-level metrics')
  args = parser.parse_args()
  dataset = args.dataset
  algorithm = args.algorithm
  run_metrics = []
  for run_idx in range(args.num_runs):
    run_seed = args.seed + run_idx
    print('\n=== Run', run_idx + 1, '/', args.num_runs, '(seed=', run_seed, ') ===')
    set_global_seed(run_seed)
    evaluator = ExplanationEvaluator(classifier_names=[algorithm])
    evaluator.load_datasets(
        [dataset],
        balance_classes=args.balance_classes,
        augment_factor=args.augment_train_factor,
        augment_drop_prob=args.augment_drop_prob,
        seed=run_seed
    )
    evaluator.vectorize_and_train()
    explain_fn = None
    if args.explainer == 'lime':
      # LIME: تقريب محلي موزون حول المثال.
      rho = 25
      kernel = lambda d: np.sqrt(np.exp(-(d**2) / rho ** 2))
      explainer = explainers.GeneralizedLocalExplainer(kernel, explainers.data_labels_distances_mapping_text, num_samples=args.num_samples, return_mean=False, verbose=False, return_mapped=True)
      explain_fn = explainer.explain_instance
    elif args.explainer == 'parzen':
      # Parzen: تقدير محلي بديل يعتمد على sigma لكل dataset/algorithm.
      sigmas = {'multi_polarity_electronics': {'tree': 0.5,
      'l1logreg': 1},
      'multi_polarity_kitchen': {'tree': 0.75, 'l1logreg': 2.0},
      'multi_polarity_dvd': {'tree': 8.0, 'l1logreg': 1},
      'multi_polarity_books': {'tree': 2.0, 'l1logreg': 2.0},
      'religion': {'tree': 1.0, 'l1logreg': 1.0}}

      explainer = parzen_windows.ParzenWindowClassifier()
      cv_preds = cross_val_predict(evaluator.classifiers[dataset][algorithm], evaluator.train_vectors[dataset], evaluator.train_labels[dataset])
      explainer.fit(evaluator.train_vectors[dataset], cv_preds)
      explainer.sigma = sigmas[dataset][algorithm]
      explain_fn = explainer.explain_instance
    elif args.explainer == 'greedy':
      # Greedy: إزالة كلمات خطوة بخطوة حسب أثرها على الاحتمال.
      explain_fn = explainers.explain_greedy
    elif args.explainer == 'random':
      # Random baseline: اختيار Features عشوائي للمقارنة المرجعية.
      explainer = explainers.RandomExplainer()
      explain_fn = explainer.explain_instance
    train_results, test_results = evaluator.measure_explanation_hability(
        explain_fn,
        max_examples=args.max_examples,
        num_features=args.num_features,
        log_every=args.log_every
    )
    run_mean = float(np.mean(test_results[dataset][algorithm])) if len(test_results[dataset][algorithm]) else 0.0
    run_metrics.append(run_mean)
    print('Run average test:', run_mean)

  print('\n=== Aggregate over runs ===')
  print('Average test:', np.mean(run_metrics), '+-', np.std(run_metrics))
  out = {
      'run_means': run_metrics,
      'mean': float(np.mean(run_metrics)),
      'std': float(np.std(run_metrics)),
      'num_runs': args.num_runs,
      'num_samples': args.num_samples,
      'num_features': args.num_features,
      'max_examples': args.max_examples,
      'seed': args.seed,
      'dataset': dataset,
      'algorithm': algorithm,
      'explainer': args.explainer
  }
  if args.json_out:
    with open(args.json_out, 'w', encoding='utf-8') as f:
      json.dump(out, f, indent=2)
    print('Saved metrics to', args.json_out)

if __name__ == "__main__":
    main()
