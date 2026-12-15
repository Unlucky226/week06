# Project 6: logistic regression from scratch

logistic.py has LogisticClassifier (gradient descent, stable sigmoid, loss from logits, unpenalised intercept, balanced weights); python3 test_logistic.py runs the error cases and the gradient check (21 checks).
analysis.ipynb runs top to bottom (about 2 minutes): gradient check, reconciliation with scikit-learn, then flagging loans graded D to G (18.5% positive) through the Project 4 pipeline (pipeline.py, reused unchanged).
reconciliation.md has the step-by-step agreement table; threshold.md has the costs, the cost curve (threshold_cost_curve.png) and the chosen threshold of 0.13.
Split 60/20/20 before anything else, penalty tuned by cross-validation on train, threshold chosen on validation, test used once; seed 42 throughout.
