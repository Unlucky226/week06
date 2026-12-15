"""
Binary logistic regression from scratch, trained by plain gradient descent.

    from logistic import LogisticClassifier
    clf = LogisticClassifier(lr=0.5, steps=20_000, l2=1e-3).fit(X, y)
    clf.predict_proba(X)          # P(y = 1) for each row
    clf.predict(X, threshold=0.2)

Objective (minimised):
    mean_i( s_i * [log(1 + exp(z_i)) - y_i * z_i] )  +  (l2 / 2) * ||w without intercept||^2
where z = X w + b and s_i are class weights (all 1 unless class_weight is set).

This matches scikit-learn's LogisticRegression with C = 1 / (n * l2): sklearn minimises
C * sum(loss) + 0.5 * ||w||^2, which is the same function multiplied by n * C.

w[0] is the intercept; w[1:] are the feature weights. The intercept is never penalised.
"""
import warnings
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def sigmoid(z):
    """1 / (1 + exp(-z)) without overflow: exp is only ever taken of a non-positive number."""
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def log_loss_from_logits(z, y, s=None):
    """Mean of s * [log(1 + exp(z)) - y z]. logaddexp(0, z) = log(1 + exp(z)), stable for any z."""
    per_row = np.logaddexp(0.0, z) - y * z
    return float(np.mean(per_row if s is None else s * per_row))


class LogisticClassifier(ClassifierMixin, BaseEstimator):
    # ClassifierMixin/BaseEstimator are only there so the class works inside sklearn Pipelines.

    def __init__(self, lr=0.1, steps=1000, l2=0.0, class_weight=None, tol=1e-9):
        self.lr = lr
        self.steps = steps
        self.l2 = l2
        self.class_weight = class_weight
        self.tol = tol

    # ---------------------------------------------------------------- input checks
    @staticmethod
    def _check_X(X):
        if hasattr(X, "toarray"):
            X = X.toarray()
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2:
            raise ValueError(f"X must be 1-D or 2-D; got {X.ndim} dimensions.")
        if X.shape[0] == 0:
            raise ValueError("X is empty.")
        if np.isnan(X).any():
            raise ValueError(f"X contains {int(np.isnan(X).sum())} NaN value(s); impute them first.")
        return X

    @staticmethod
    def _check_y(y, n):
        y = np.asarray(y, dtype=float).ravel()
        if len(y) != n:
            raise ValueError(f"X and y have mismatched lengths: X has {n} rows, y has {len(y)} labels.")
        if np.isnan(y).any():
            raise ValueError(f"y contains {int(np.isnan(y).sum())} NaN value(s).")
        bad = np.setdiff1d(np.unique(y), [0.0, 1.0])
        if bad.size:
            raise ValueError(f"labels must be 0 or 1; found {bad[:5].tolist()}.")
        return y

    def _sample_weights(self, y):
        """Per-row weights, normalised so their mean is 1 (so l2 means the same thing with or without them)."""
        if self.class_weight is None:
            return np.ones_like(y)
        if self.class_weight == "balanced":
            n1 = y.sum()
            n0 = len(y) - n1
            if n0 == 0 or n1 == 0:
                raise ValueError("class_weight='balanced' needs both classes in y.")
            weights = {0: len(y) / (2 * n0), 1: len(y) / (2 * n1)}
        else:
            weights = self.class_weight
        s = np.where(y == 1, weights[1], weights[0]).astype(float)
        return s / s.mean()

    # ---------------------------------------------------------------- the maths
    def loss_and_gradient(self, w, Xa, y, s):
        """Objective and its gradient at w. Xa already has a leading column of ones."""
        z = Xa @ w
        loss = log_loss_from_logits(z, y, s) + 0.5 * self.l2 * (w[1:] @ w[1:])
        grad = Xa.T @ (s * (sigmoid(z) - y)) / len(y)
        grad[1:] += self.l2 * w[1:]              # intercept (grad[0]) gets no penalty
        return loss, grad

    def fit(self, X, y):
        X = self._check_X(X)
        y = self._check_y(y, X.shape[0])
        s = self._sample_weights(y)
        Xa = np.column_stack([np.ones(len(X)), X])
        w = np.zeros(Xa.shape[1])
        self.converged_at = None
        for step in range(1, self.steps + 1):
            loss, grad = self.loss_and_gradient(w, Xa, y, s)
            if np.max(np.abs(grad)) < self.tol:
                self.converged_at = step
                break
            w -= self.lr * grad
        else:
            warnings.warn(f"did not converge in {self.steps} steps: largest gradient entry "
                          f"{np.max(np.abs(grad)):.2e} > tol {self.tol:g}", RuntimeWarning)
        self.w = w
        self.final_loss_ = loss
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        return self

    # ---------------------------------------------------------------- using it
    def decision_function(self, X):
        if not hasattr(self, "w"):
            raise RuntimeError("This LogisticClassifier is not fitted yet; call fit first.")
        X = self._check_X(X)
        if X.shape[1] != len(self.w) - 1:
            raise ValueError(f"X has {X.shape[1]} features; the model was fitted on {len(self.w) - 1}.")
        return self.w[0] + X @ self.w[1:]

    def predict_proba(self, X):
        """P(y = 1) for each row, as a 1-D array."""
        return sigmoid(self.decision_function(X))

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def score(self, X, y, sample_weight=None):
        """Accuracy at threshold 0.5 (sklearn's convention for classifiers)."""
        return float(np.mean(self.predict(X) == np.asarray(y).ravel()))
