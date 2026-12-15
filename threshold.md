# Choosing the threshold (R6)

The model flags loan applications likely to be graded D to G (high risk) for a full manual underwriting review. Unflagged applications go through the automated fast track. Lending Club data, so costs are in US dollars.

## 1. Costs, written before computing anything

**False positive: $90** (a low-risk applicant is sent to review for nothing). An underwriter spends about 45 minutes on the file at a loaded cost of $40 an hour, which is $30. The delay also loses about 1 in 10 of these applicants to a faster lender, and each is worth about $600 of lifetime margin, adding $60.

**False negative: $600** (a high-risk applicant goes through the fast track unchecked). The median loan in the training data is $14,000, and I assume a review would have lowered this borrower's chance of default by about 6 percentage points (by catching overstated income or declining the worst cases). With 70% of the balance lost on default, that is 14,000 x 0.06 x 0.7, about $590, rounded to $600.

The numbers are assumptions, but each comes from a stated quantity that can be argued with. A miss costs about 6.7 false alarms.

## 2. Formula vs sweep

| | Threshold | Validation cost per 1,000 applications | Test cost per 1,000 applications |
|---|---|---|---|
| Formula: 90 / (90 + 600) | 0.130 | $48,915 | $53,565 |
| Sweep on the validation split | 0.12 | $47,520 | $52,830 |
| Default | 0.5 | $89,205 | $88,440 |
| For reference: flag nobody | | $111,000 | $111,000 |

The threshold was chosen on the validation split; the test split was used only to report these costs. The formula and the sweep agree closely because the model's probabilities are calibrated (expected calibration error 0.014 on test). I use the formula value, 0.13: it comes from the costs, not from 2,000 validation rows, and it sits inside the flat band below.

## 3. The cost curve

![Validation cost per 1,000 applications against threshold](threshold_cost_curve.png)

The curve is a V, flat only at the very bottom. Thresholds from 0.10 to 0.14 all stay within 5% of the minimum, so 0.12 against 0.13 is noise and quoting a third decimal would mean nothing. But the walls are steep: 0.05 or 0.20 costs about 20% more than the minimum, 0.30 costs 44% more, and the default 0.5 costs almost twice as much. The rough location of the threshold matters a lot; the exact digit does not.

## 4. What changes at 0.13 (test split, 2,000 applications)

| At threshold 0.5 | Fast track | Flagged for review |
|---|---|---|
| Actually low-risk (A to C) | 1,578 | 52 |
| Actually high-risk (D to G) | 287 | 83 |

| At threshold 0.13 | Fast track | Flagged for review |
|---|---|---|
| Actually low-risk (A to C) | 933 | 697 |
| Actually high-risk (D to G) | 74 | 296 |

In plain language, per 1,000 applications: at 0.13 the review team checks about 500 applications instead of about 70, and catches 80% of high-risk applicants instead of 22%. High-risk applicants slipping through the fast track fall from 144 to 37.

Who it affects: the underwriters take on about seven times the workload; 348 low-risk applicants per 1,000 (instead of 26) wait for a review they did not need, and some of them leave; and the lender avoids most of the losses from fast-tracking risky loans. Net effect on the test split: cost falls from about $88,000 to about $54,000 per 1,000 applications.

If the review team cannot absorb 500 files per 1,000 applications, the costs above are wrong (the real cost of a false positive is higher) and the threshold should be recomputed from the formula with the new number.
