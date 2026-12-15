"""
Checks for logistic.py: R1's stability and error cases, and R2's gradient check.
Run:  python3 test_logistic.py      (prints every check, then a pass/fail summary)
"""
import sys
import warnings
import numpy as np
from logistic import LogisticClassifier, log_loss_from_logits, sigmoid

RESULTS = []


def check(name, passed, detail=""):
    RESULTS.append(bool(passed))
    print(f"{'PASS' if passed else 'FAIL'}  {name}" + (f"   ({detail})" if detail else ""))


def raises(fn, exc, words):
    try:
        fn()
    except exc as e:
        return words in str(e)
    return False


def numerical_gradient(f, w, h=1e-6):
    g = np.zeros_like(w)
    for j in range(len(w)):
        e = np.zeros_like(w)
        e[j] = h
        g[j] = (f(w + e) - f(w - e)) / (2 * h)
    return g


rng = np.random.default_rng(0)
n, p = 500, 6
X = rng.normal(size=(n, p))
true_w = rng.normal(size=p)
y = (rng.random(n) < sigmoid(X @ true_w - 1.5)).astype(float)
Xa = np.column_stack([np.ones(n), X])

# ---------------------------------------------------------------- R1: stability at extreme logits
print("\nStability at z = +-1000")
with warnings.catch_warnings():
    warnings.simplefilter("error")            # any overflow warning fails the check
    try:
        s = sigmoid(np.array([-1000.0, 0.0, 1000.0]))
        ok = np.isfinite(s).all() and s[0] == 0.0 and s[1] == 0.5 and s[2] == 1.0
    except Warning:
        ok = False
    check("sigmoid(-1000, 0, 1000) = (0, 0.5, 1) with no overflow warning", ok, str(s))
    try:
        z = np.array([1000.0, -1000.0, 1000.0, -1000.0])
        t = np.array([0.0, 1.0, 1.0, 0.0])
        per_row = [log_loss_from_logits(z[i:i + 1], t[i:i + 1]) for i in range(4)]
        ok = np.allclose(per_row, [1000, 1000, 0, 0])
    except Warning:
        ok = False
    check("loss from logits at z = +-1000 is (1000, 1000, 0, 0), not nan or inf", ok, str(per_row))

# ---------------------------------------------------------------- R1: error cases
print("\nError cases")
m = LogisticClassifier(lr=0.5, steps=100)
check("labels outside {0,1} -> ValueError", raises(lambda: m.fit(X, y * 2), ValueError, "labels must be 0 or 1"))
check("mismatched lengths -> ValueError", raises(lambda: m.fit(X, y[:-1]), ValueError, "mismatched lengths"))
X_nan = X.copy()
X_nan[3, 2] = np.nan
check("NaN in X -> ValueError", raises(lambda: m.fit(X_nan, y), ValueError, "NaN"))
y_nan = y.copy()
y_nan[0] = np.nan
check("NaN in y -> ValueError", raises(lambda: m.fit(X, y_nan), ValueError, "NaN"))
check("predict before fit -> RuntimeError",
      raises(lambda: LogisticClassifier().predict(X), RuntimeError, "not fitted"))

# ---------------------------------------------------------------- R1: intercept, weights, convergence
print("\nIntercept, class weights, convergence")
# With an unpenalised intercept, the optimum sets d(loss)/d(intercept) = mean(p - y) = 0, so the
# average predicted probability equals the base rate exactly, however strong the penalty.
strong = LogisticClassifier(lr=0.3, steps=100_000, l2=1.0, tol=1e-12).fit(X, y)
loose = LogisticClassifier(lr=0.3, steps=100_000, l2=0.0, tol=1e-10).fit(X, y)
check("strong l2 shrinks the feature weights",
      np.abs(strong.w[1:]).max() < 0.5 * np.abs(loose.w[1:]).max(),
      f"largest {np.abs(strong.w[1:]).max():.3f} vs {np.abs(loose.w[1:]).max():.3f} unpenalised")
gap = abs(strong.predict_proba(X).mean() - y.mean())
check("...but mean predicted probability still equals the base rate: the intercept is not penalised",
      gap < 1e-10, f"gap {gap:.1e}")
s = LogisticClassifier(class_weight="balanced")._sample_weights(y)
check("balanced weights have mean exactly 1", abs(s.mean() - 1) < 1e-12, f"{s.mean():.15f}")
check("balanced weights give both classes equal total weight",
      abs(s[y == 1].sum() - s[y == 0].sum()) < 1e-9, f"{s[y == 1].sum():.1f} vs {s[y == 0].sum():.1f}")
s = LogisticClassifier(class_weight={0: 1, 1: 9})._sample_weights(y)
check("a dict of class weights is also normalised to mean 1, keeping the 9:1 ratio",
      abs(s.mean() - 1) < 1e-12 and abs(s[y == 1][0] / s[y == 0][0] - 9) < 1e-12)
done = LogisticClassifier(lr=0.5, steps=50_000, l2=0.01, tol=1e-8).fit(X, y)
check("converged_at records the step when the gradient fell below tol",
      done.converged_at is not None and done.converged_at < 50_000, f"step {done.converged_at}")
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    short = LogisticClassifier(lr=0.5, steps=5, tol=1e-12).fit(X, y)
check("too few steps -> converged_at is None and a RuntimeWarning is raised",
      short.converged_at is None and any(issubclass(c.category, RuntimeWarning) for c in caught))
check("predict(threshold=t) agrees with predict_proba >= t",
      np.array_equal(done.predict(X, threshold=0.3), (done.predict_proba(X) >= 0.3).astype(int)))

# ---------------------------------------------------------------- R2: gradient check
print("\nGradient check: X^T (p - y) / n against central differences, h = 1e-6")
plain = LogisticClassifier(l2=0.0)
ones = np.ones(n)
points = {
    "zero vector": np.zeros(p + 1),
    "small random": rng.normal(scale=0.1, size=p + 1),
    "random": rng.normal(size=p + 1),
    "near the optimum": done.w.copy(),
    "far from the optimum": rng.normal(scale=20, size=p + 1),
}
for label, w in points.items():
    analytic = plain.loss_and_gradient(w, Xa, y, ones)[1]
    numeric = numerical_gradient(lambda v: plain.loss_and_gradient(v, Xa, y, ones)[0], w)
    worst = np.max(np.abs(analytic - numeric))
    check(f"{label:22s} worst abs error {worst:.1e}", worst < 1e-6)

# the same check with l2 and class weights switched on
full = LogisticClassifier(l2=0.3, class_weight="balanced")
s = full._sample_weights(y)
w = rng.normal(size=p + 1)
analytic = full.loss_and_gradient(w, Xa, y, s)[1]
numeric = numerical_gradient(lambda v: full.loss_and_gradient(v, Xa, y, s)[0], w)
worst = np.max(np.abs(analytic - numeric))
check(f"with l2 = 0.3 and balanced weights: worst abs error {worst:.1e}", worst < 1e-6)

print(f"\n{sum(RESULTS)} of {len(RESULTS)} checks passed.")
sys.exit(0 if all(RESULTS) else 1)
