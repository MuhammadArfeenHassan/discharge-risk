# Stability across 5 random patient splits

Each split: train / validation / test by patient, models refit, 20% call budget.

| Scorer | AUROC (mean, range) | Readmissions reached (mean, range) |
|---|---|---|
| Prior hospital stays (rule of thumb) | 0.611 (0.600 to 0.618) | 34.6% (33.8% to 35.3%) |
| LACE index | 0.570 (0.567 to 0.576) | 27.5% (26.4% to 28.4%) |
| Logistic regression | 0.663 (0.656 to 0.670) | 37.6% (36.3% to 38.6%) |
| Gradient-boosted trees | 0.675 (0.671 to 0.679) | 39.5% (38.5% to 40.9%) |

Gradient-boosted trees minus LACE, readmissions reached: +12.1 pts on average (+10.9 to +13.0).

## Fairness across splits (gradient-boosted trees)

Gap = the group's share of readmissions reached minus the share reached overall, in the same split. "Mixed" means the gap changed sign between splits, so a single split can't tell you the group is under- or over-served.

| Attribute | Group | Readmissions per split | Reached (mean, range) | Gap vs overall (mean, range) | Direction |
|---|---|---|---|---|---|
| age | 50-64 | 333 | 39.8% (35% to 42%) | +0.2 pts (-3.3 to +2.7) | mixed |
| age | 65-79 | 1,124 | 38.8% (37% to 42%) | -0.7 pts (-1.9 to +0.6) | mixed |
| age | 80+ | 460 | 36.8% (33% to 39%) | -2.7 pts (-6.8 to -1.5) | always below |
| age | under 50 | 334 | 45.3% (43% to 49%) | +5.7 pts (+1.6 to +10.1) | always above |
| insurance | Medicaid | 79 | 45.5% (39% to 52%) | +6.0 pts (-0.0 to +13.5) | mixed |
| insurance | Medicare | 762 | 36.3% (33% to 39%) | -3.3 pts (-5.0 to -1.6) | always below |
| insurance | Not recorded | 905 | 45.0% (43% to 48%) | +5.5 pts (+4.1 to +7.8) | always above |
| insurance | Other insurance | 504 | 33.9% (32% to 37%) | -5.7 pts (-8.0 to -2.5) | always below |
| race | AfricanAmerican | 429 | 41.9% (37% to 44%) | +2.4 pts (-2.8 to +4.0) | mixed |
| race | Caucasian | 1,700 | 39.2% (38% to 41%) | -0.4 pts (-0.9 to +0.7) | mixed |
| race | Hispanic | 42 | 42.8% (36% to 47%) | +3.3 pts (-3.4 to +8.9) | mixed |
| race | Other or unknown | 79 | 32.5% (29% to 36%) | -7.0 pts (-10.3 to -3.5) | always below |
| sex | Female | 1,244 | 41.4% (40% to 42%) | +1.8 pts (-0.2 to +3.2) | mixed |
| sex | Male | 1,006 | 37.2% (35% to 41%) | -2.3 pts (-4.1 to +0.3) | mixed |

Run time 88 s.
