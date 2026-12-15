# Reconciliation with scikit-learn (R3)

Data: breast-cancer set (569 rows, 30 features), standardised. Both models are fitted to the same matrix. Each number is the largest absolute difference over all 31 parameters (intercept plus 30 weights). Produced by section 2 of analysis.ipynb.

| Step | What changed | Max difference |
|---|---|---|
| 1. Raw | My defaults (no penalty, 5,000 steps) vs LogisticRegression() defaults | 1.17 |
| 2. Penalty matched | l2 = 1/(n C) = 1.757e-3 | 1.42e-2 |
| 3. Intercept convention | vs liblinear, which penalises the intercept: 3.97e-2. vs lbfgs, which does not (like mine): 1.42e-2 | 1.42e-2 |
| 4. Tolerances tightened | Mine tol 1e-12 (converged at step 35,542); sklearn tol 1e-12, max_iter 100,000 (stopped after 49 iterations) | 1.13e-6 |
| 5. Final check | vs sklearn's Newton solver at tol 1e-12 (9 iterations) | 5.43e-10 |

## What each step fixed

1. The two models were solving different problems. Scikit-learn's default has an L2 penalty (C = 1); mine has none.
2. Scikit-learn minimises C times the summed loss plus half the squared weights. I minimise the average loss plus l2/2 times the squared weights. These are the same function when l2 = 1/(n C). The remaining 1.4e-2 is because neither solver had finished.
3. Confirmed that lbfgs does not penalise the intercept: at C = 1e-8 its weights are all below 2e-6 while its intercept is 0.521149, which is logit(base rate) = 0.521150. Liblinear, which does penalise it, sits further away (3.97e-2 against 1.42e-2).
4. With both tolerances tightened the gap falls to about 1e-6 and no further.

## Why the final difference is not zero

Each solver stops when its own rule says "close enough", and how close that is can be measured. On my objective, the largest gradient entry at each solution is:

| Solution | Largest gradient entry | Bound on distance from the true optimum |
|---|---|---|
| Mine | 1.0e-12 | 3.2e-9 |
| sklearn lbfgs | 1.1e-8 | 3.4e-5 |
| sklearn Newton | 3.0e-13 | 9.7e-10 |

The bound is the gradient times the square root of 31, divided by the smallest curvature of the objective (1.75e-3).

Scikit-learn's lbfgs also stops when the loss stops changing (relative change near machine precision). Near the optimum the loss changes with the square of the step, so it halts with a gradient around 1e-8 however small tol is set. That is why step 4 stalls at 1.1e-6, inside its bound. Against the Newton solver, which gets the gradient down to 3e-13, the gap falls to 5.4e-10, inside my own bound of 3.2e-9.

So the agreement below 1e-8 in step 5 is not a model compared with itself: it is two different solvers (gradient descent and Newton's method), each run until its gradient was around 1e-12, and the remaining gap is what those gradients allow. Two iterative solvers never agree exactly; the difference is how close each was asked to get.
