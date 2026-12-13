import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def find_best_split(feature_vector, target_vector, min_samples_leaf=1):
    order = np.argsort(feature_vector)
    x = np.asarray(feature_vector, dtype=float)[order]
    y = np.asarray(target_vector)[order]
    n = len(x)
    left = np.flatnonzero(x[:-1] != x[1:]) + 1
    left = left[(left >= min_samples_leaf) & (n-left >= min_samples_leaf)]
    if not left.size:
        return np.array([]), np.array([]), None, None

    thresholds = (x[left-1] + x[left]) / 2
    right = n - left
    a = y.cumsum()[left-1]
    b = y.sum() - a
    ginis = -2/n * (a*(left-a)/left + b*(right-b)/right)
    best = ginis.argmax()
    return thresholds, ginis, thresholds[best], ginis[best]


class DecisionTree(ClassifierMixin, BaseEstimator):
    def __init__(self, feature_types, max_depth=None, min_samples_split=None, min_samples_leaf=None):
        self.feature_types = feature_types
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf

    def fit(self, X, y):
        X = np.asarray(X)
        self.classes_, labels = np.unique(y, return_inverse=True)
        if len(self.classes_) > 2:
            raise ValueError('Только бинарная классификация')
        self.n_features_in_ = X.shape[1]
        if len(self.feature_types) != X.shape[1] or set(self.feature_types) - {'real', 'categorical'}:
            raise ValueError('Проверьте типы признаков')
        self.depth_ = 0
        self._tree = self._fit_node(X, labels, 0)
        return self

    def _fit_node(self, X, y, depth):
        self.depth_ = max(self.depth_, depth)
        leaf = {'class': self.classes_[np.bincount(y).argmax()]}
        if (np.all(y == y[0]) or len(y) < (self.min_samples_split or 2)
                or (self.max_depth is not None and depth >= self.max_depth)):
            return leaf

        best = -np.inf
        node = None
        for j, kind in enumerate(self.feature_types):
            x = X[:, j]
            if kind == 'categorical':
                cats, ids = np.unique(x, return_inverse=True)
                rates = np.bincount(ids, weights=y) / np.bincount(ids)
                rank = rates.argsort(kind='stable').argsort()
                x = rank[ids]
            else:
                x = x.astype(float)
            if x.min() == x.max():
                continue
            _, _, threshold, score = find_best_split(x, y, self.min_samples_leaf or 1)
            if score is None or score <= best:
                continue
            best = score
            mask = x < threshold
            node = {'feature': j}
            if kind == 'categorical':
                node['categories'] = set(cats[rank < threshold])
            else:
                node['threshold'] = threshold

        if node is None:
            return leaf
        node['left'] = self._fit_node(X[mask], y[mask], depth+1)
        node['right'] = self._fit_node(X[~mask], y[~mask], depth+1)
        return node

    def _predict_node(self, x, node):
        while 'class' not in node:
            value = x[node['feature']]
            if 'categories' in node:
                left = value in node['categories']
            else:
                left = float(value) < node['threshold']
            node = node['left'] if left else node['right']
        return node['class']

    def predict(self, X):
        return np.array([self._predict_node(x, self._tree) for x in np.asarray(X)])