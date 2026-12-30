# Who to call after discharge: results

99,340 eligible hospital stays (69,987 patients); 30-day readmission rate 11.4%. Test set: 19,944 stays from 13,998 patients no model saw. Seed 0.

## Calling a fixed share of discharged patients

"Reached" = share of all 30-day readmissions in the test set that are among the patients called.

| Scorer | AUROC | Avg. precision | Reached, calling 5% | Reached, calling 10% | Reached, calling 20% | Reached, calling 30% |
|---|---|---|---|---|---|---|
| Prior hospital stays (rule of thumb) | 0.600 | 0.188 | 12.3% | 20.4% | 33.8% | 45.6% |
| LACE index | 0.569 | 0.138 | 7.3% | 14.6% | 27.0% | 36.8% |
| Logistic regression | 0.665 | 0.210 | 13.2% | 22.2% | 37.5% | 50.6% |
| Gradient-boosted trees | 0.675 | 0.226 | 14.1% | 24.4% | 39.2% | 51.6% |

At a 20% budget (3,989 calls in the test set):

- Prior hospital stays (rule of thumb): reaches 745 of 2,206 readmissions (33.8%); 18.7% of those called come back (base rate 11.1%).
- LACE index: reaches 596 of 2,206 readmissions (27.0%); 14.9% of those called come back (base rate 11.1%).
- Logistic regression: reaches 827 of 2,206 readmissions (37.5%); 20.7% of those called come back (base rate 11.1%).
- Gradient-boosted trees: reaches 864 of 2,206 readmissions (39.2%); 21.7% of those called come back (base rate 11.1%).

## Is the gain real?

Paired bootstrap over patients, 95% interval. Recall at a 20% call budget.

| Comparison | Recall difference | AUROC difference |
|---|---|---|
| Gradient-boosted trees vs LACE | +12.1 pts [+9.7, +14.4] | +0.106 [+0.092, +0.121] |
| Gradient-boosted trees vs prior stays | +5.4 pts [+3.7, +7.0] | +0.074 [+0.062, +0.087] |
| Gradient-boosted trees vs logistic regression | +1.7 pts [+0.1, +3.0] | +0.009 [+0.004, +0.015] |

## Calibration

Does a predicted 20% risk mean 1 in 5 come back?

| Model | Mean predicted | Observed | Calibration slope | Brier score |
|---|---|---|---|---|
| Logistic regression | 11.4% | 11.1% | 1.02 | 0.0945 |
| Gradient-boosted trees | 11.3% | 11.1% | 1.03 | 0.0936 |

A slope below 1 means the predictions are spread too wide (too sure); above 1, too narrow.

## Fairness audit (Gradient-boosted trees, one shared 20% cut-off)

Race and sex are not model inputs; they are used only here. AUROC is left out for groups under 100 stays. The interval is for the share of that group's readmissions reached.

| Attribute | Group | Test stays | Readmit rate | Called | Readmissions reached (95% interval) | Readmissions | AUROC | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| age | 50-64 | 3,436 | 9.5% | 16.9% | 41.3% (36% to 47%) | 327 | 0.716 | 10.3% |
| age | 65-79 | 9,454 | 11.5% | 20.1% | 37.3% (34% to 40%) | 1,087 | 0.658 | 11.4% |
| age | 80+ | 3,778 | 12.0% | 23.1% | 37.4% (33% to 42%) | 452 | 0.624 | 12.7% |
| age | under 50 | 3,276 | 10.4% | 19.4% | 45.6% (40% to 51%) | 340 | 0.721 | 10.6% |
| race | AfricanAmerican | 3,775 | 11.5% | 22.7% | 43.2% (39% to 48%) | 433 | 0.670 | 11.7% |
| race | Caucasian | 14,802 | 11.1% | 19.7% | 38.5% (36% to 41%) | 1,643 | 0.675 | 11.3% |
| race | Hispanic | 415 | 9.6% | 20.5% | 42.5% (29% to 58%) | 40 | 0.711 | 10.9% |
| race | Other or unknown | 952 | 9.5% | 13.9% | 30.0% (22% to 40%) | 90 | 0.666 | 9.9% |
| sex | Female | 10,877 | 11.5% | 21.2% | 42.3% (40% to 45%) | 1,247 | 0.688 | 11.6% |
| sex | Male | 9,067 | 10.6% | 18.5% | 35.0% (32% to 38%) | 959 | 0.657 | 11.0% |
| insurance | Medicaid | 656 | 10.5% | 22.1% | 39.1% (28% to 51%) | 69 | 0.654 | 11.4% |
| insurance | Medicare | 6,277 | 11.8% | 21.8% | 37.2% (34% to 41%) | 740 | 0.631 | 12.3% |
| insurance | Not recorded | 8,051 | 11.6% | 22.6% | 43.3% (40% to 46%) | 934 | 0.679 | 11.5% |
| insurance | Other insurance | 4,960 | 9.3% | 13.3% | 34.1% (30% to 39%) | 463 | 0.712 | 9.8% |

## Where patients went after discharge (all eligible stays)

| Discharged to | Stays | 30-day readmission rate |
|---|---|---|
| Home | 60,232 | 9.3% |
| Nursing facility (SNF) | 14,065 | 14.8% |
| Home with home health care | 13,010 | 12.7% |
| Other facility (rehab, long-term care, other hospital) | 6,724 | 19.9% |
| Not recorded | 4,686 | 11.8% |
| Left against medical advice | 623 | 14.4% |

## What drives the predictions

Logistic regression, largest odds ratios (numeric inputs per standard deviation):

| input | odds_ratio |
|---|---|
| discharge_group_other_facility | 1.54 |
| number_inpatient | 1.38 |
| discharge_group_home | 0.74 |
| lace | 1.2 |
| specialty_Surgery-Cardiovascular/Thoracic | 0.85 |
| diag_3_group_missing | 0.87 |
| payer_unknown | 1.14 |
| specialty_Orthopedics-Reconstructive | 0.88 |
| specialty_ObstetricsandGynecology | 0.88 |
| discharge_group_home_health | 0.88 |
| specialty_Cardiology | 0.89 |
| diag_1_group_respiratory | 0.89 |

Gradient-boosted trees, AUROC drop when the input is shuffled (test set):

| input | auroc_drop |
|---|---|
| number_inpatient | 0.0668 |
| discharge_group | 0.0450 |
| diag_1_group | 0.0063 |
| payer | 0.0062 |
| specialty | 0.0054 |
| lace | 0.0036 |
| number_diagnoses | 0.0030 |
| diabetes_med | 0.0026 |
| diag_2_group | 0.0020 |
| age_years | 0.0016 |
| time_in_hospital | 0.0015 |
| admission_type | 0.0015 |

## Settings chosen on validation

- Logistic regression: {'C': 0.01, 'valid_auroc': 0.6599}
- Gradient-boosted trees: {'learning_rate': 0.05, 'max_leaf_nodes': 31, 'max_iter': 150, 'valid_auroc': 0.6702}

Run time 55 s.
