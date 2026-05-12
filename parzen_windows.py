import numpy as np
import scipy as sp
import argparse
import evaluate_explanations
import sys
import xgboost
from sklearn import linear_model
from sklearn import svm
from sklearn import tree
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from load_datasets import LoadDataset
sys.path.append('..')
from sklearn import ensemble
from sklearn import neighbors
import embedding_forest
def get_classifier(name, vectorizer):
  if name == 'logreg':
    return linear_model.LogisticRegression(fit_intercept=True)
  if name == 'random_forest':
    return ensemble.RandomForestClassifier(n_estimators=1000, random_state=1, max_depth=5, n_jobs=10)
  if name == 'svm':
    return svm.SVC(probability=True, kernel='rbf', C=10,gamma=0.001)
  if name == 'tree':
    return tree.DecisionTreeClassifier(random_state=1)
  if name == 'neighbors':
    return neighbors.KNeighborsClassifier()
  if name == 'embforest':
    return embedding_forest.EmbeddingForest(vectorizer)
class ParzenWindowClassifier:
    def __init__(self):
        #self.kernel = lambda x, sigma : np.exp(-.5 * x.dot(x.T)[0,0] / sigma ** 2) / (np.sqrt(2 * np.pi * sigma **2))
        self.kernel = lambda x, sigma: np.array(np.exp(-.5 * x.power(2).sum(axis=1) / sigma ** 2) / (np.sqrt(2 * np.pi * sigma **2))).flatten()

    def _row_to_dense(self, x):
        if sp.sparse.issparse(x):
            return np.asarray(x.toarray()).reshape(-1)
        return np.asarray(x).reshape(-1)

    def fit(self, X, y):
        self.X = X.toarray()
        self.y = y
        self.ones = y==1
        self.zeros = y==0
    def predict(self, x):
        x_arr = self._row_to_dense(x)
        b = sp.sparse.csr_matrix(self.X - x_arr)
        #pr = np.array([self.kernel(z, self.sigma) for z in b])
        pr = self.kernel(b, self.sigma)
        prob = sum(pr[self.ones]) / sum(pr)
        #print prob
        return int(prob > .5)
    def predict_proba(self, x):
        x_arr = self._row_to_dense(x)
        b = sp.sparse.csr_matrix(self.X - x_arr)
        #pr = np.array([self.kernel(z, self.sigma) for z in b])
        pr = self.kernel(b, self.sigma)
        prob = sum(pr[self.ones]) / sum(pr)
        return np.array([1 - prob, prob])
    def find_sigma(self, sigmas_to_try, cv_X, cv_y):
        self.sigma = sigmas_to_try[0]
        best_mistakes = 2**32 - 1
        best_sigma = self.sigma
        for sigma in sorted(sigmas_to_try):
            self.sigma = sigma
            preds = []
            for i in range(cv_X.shape[0]):
              preds.append(self.predict(cv_X[i]))
            mistakes = sum(cv_y != np.array(preds))
            print(sigma, mistakes)
            sys.stdout.flush()
            if mistakes < best_mistakes:
                best_mistakes = mistakes
                best_sigma = sigma
        print('Best sigma achieves ', best_mistakes, 'mistakes. Disagreement=', float(best_mistakes) / cv_X.shape[0])
        self.sigma = best_sigma
    def explain_instance(self, x, _, __,num_features,___=None):
        x_arr = self._row_to_dense(x)
        minus = self.X - x_arr
        b = sp.sparse.csr_matrix(minus)
        ker = self.kernel(b, self.sigma)
        #ker = np.array([self.kernel(z, self.sigma) for z in b])
        times = np.multiply(minus, ker[:,np.newaxis])
        sumk_0= sum(ker[self.zeros])
        sumk_1= sum(ker[self.ones])
        sumt_0 = sum(times[self.zeros])
        sumt_1 = sum(times[self.ones])
        sumk_total = sumk_0 + sumk_1
        exp = (sumk_0 * sumt_1 - sumk_1 * sumt_0) / (self.sigma **2 * sumk_total ** 2)
        features = x.nonzero()[1] if sp.sparse.issparse(x) else np.nonzero(x_arr)[0]
        values = np.asarray(exp[features]).reshape(-1)
        return sorted(zip(features, values), key=lambda x:np.abs(x[1]), reverse=True)[:num_features]
def main():
  parser = argparse.ArgumentParser(description='Visualize some stuff')
  parser.add_argument('--dataset', '-d', type=str, required=True,help='dataset name')
  parser.add_argument('--algorithm', '-a', type=str, required=True, help='algorithm_name')
  args = parser.parse_args()

  train_data, train_labels, test_data, test_labels, _ = LoadDataset(args.dataset)
  vectorizer = CountVectorizer(lowercase=False, binary=True)
  train_vectors = vectorizer.fit_transform(train_data)
  train_v, train_cv, y_v, y_cv = train_test_split(
      train_vectors, train_labels, test_size=0.2, random_state=1, shuffle=True
  )
  print('train_size', train_v.shape[0])
  print('cv_size', train_cv.shape[0])
  classifier = get_classifier(args.algorithm, vectorizer)
  classifier.fit(train_v, y_v)
  print('train accuracy:', accuracy_score(y_v, classifier.predict(train_v)))
  print('cv accuracy:', accuracy_score(y_cv, classifier.predict(train_cv)))
  yhat_v = classifier.predict(train_v)
  yhat_cv = classifier.predict(train_cv)
  p = ParzenWindowClassifier()
  p.fit(train_v, yhat_v)
  p.find_sigma([0.1, .25, .5, .75, 1,2,3,4,5,6,7,8,9,10], train_cv, yhat_cv)
  print('Best sigma:', p.sigma)

if __name__ == "__main__":
    main()
