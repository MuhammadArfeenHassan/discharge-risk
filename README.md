# Who to call after discharge, and where patients do well next

![tests](https://github.com/MuhammadArfeenHassan/discharge-risk/actions/workflows/tests.yml/badge.svg)

Two questions a hospital's care-transitions team faces every day, answered with public data:

1. **We can only call some of the patients we discharge. Which ones?** A readmission-risk model on
   99,340 real hospital stays, compared with the LACE index many hospitals already use, judged by
   how many of the patients who come back within 30 days you actually reach for a fixed number of calls.
2. **Patients sent to a nursing facility come back more often. Which facilities do well?** An
   Indianapolis-area scorecard from CMS Care Compare, built on the outcomes CMS's own confidence
   intervals can actually tell apart.

- **Patient-level splits**: no patient's later stay is scored by a model that saw an earlier one
- **The comparison that matters**: readmissions reached at a 5/10/20/30% call budget, against LACE
  and a rule of thumb, with paired-bootstrap intervals
- **Checked five ways**: calibration, a fairness audit by age, race, sex and insurance, and the whole
  study repeated on 5 random patient splits so one lucky split can't make the headline
- **The scorecard says what it can't tell**: facilities are ranked only where CMS's 95% intervals
  separate them
- **Tested**: 10 tests on synthetic data in the exact UCI and CMS formats, run by GitHub Actions on
  Linux and Windows, Python 3.10 and 3.12

## Part 1: who to call

UCI *Diabetes 130-US Hospitals* (1999-2008): 101,766 stays of patients with diabetes. Stays that
ended in death or hospice are dropped (they can't be readmitted), leaving 99,340 stays from 69,987
patients; 11.4% came back within 30 days. Patients are split 60/20/20 into train, validation and test.

**Readmissions reached when calling 20% of discharged patients**, averaged over 5 random patient splits
([`results/stability_report.md`](results/stability_report.md)):

| Who gets called | AUROC | Readmissions reached |
|---|---|---|
| LACE index (what many hospitals use) | 0.570 | 27.5% (26.4 to 28.4) |
| Most prior hospital stays (rule of thumb) | 0.611 | 34.6% (33.8 to 35.3) |
| Logistic regression | 0.663 | 37.6% (36.3 to 38.6) |
| **Gradient-boosted trees** | **0.675** | **39.5% (38.5 to 40.9)** |

![Readmissions reached by share of patients called](results/capacity_curve.png)

**What it shows**

- **The model reaches 12 points more readmissions than LACE for the same number of calls**: +12.1
  on average across the 5 splits (+10.9 to +13.0). In the first split that is 864 of 2,206 readmissions
  instead of 596, from 3,989 calls. Against the rule of thumb the gain is about 5 points
  (+5.4, interval +3.7 to +7.0). Trees beat logistic regression by only 1.7 points, so the simpler,
  explainable model gives up little.
- **The predictions mean what they say.** Calibration slope 1.03; a predicted 20% risk means about
  1 in 5 come back ([chart](results/calibration.png)).
- **Where patients go matters.** 30-day readmission: 9.3% after going home, 12.7% with home health,
  14.8% after a nursing facility, 19.9% after rehab, long-term care or another hospital. After prior
  hospital stays, discharge destination is the model's strongest signal. That's why Part 2 exists.
- **One split's fairness audit is not enough.** In the first split, men's readmissions looked under-
  reached (35% vs 42% for women, with non-overlapping intervals). Over 5 splits that gap changes sign,
  as does the Black/white comparison. What holds in every split: patients 80+ (-2.7 points vs.
  overall) and Medicare patients (-3.3) are reached slightly less, and the small "other or unknown"
  race group least (-7.0, about 80 readmissions per split). Race and sex are not model inputs.
- **The model leans on a data-entry quirk.** Stays with no insurance code recorded are always over-
  reached (+5.5 points): a missing code predicts readmission in these hospitals. It wouldn't transfer to
  a hospital that records insurance for everyone, which is a reason to retrain on local data.

Full single-split report: [`results/readmission_report.md`](results/readmission_report.md).

## Part 2: where patients do well next

CMS Care Compare, November 2026: 14,681 US nursing facilities, 114 in the Indianapolis area (Marion
and the 8 surrounding counties). CMS publishes two post-acute outcomes with stay counts, 95% intervals,
and a verdict on whether each facility is better, worse, or no different from the national rate:

| Outcome | Where | Rated | Better than US | No different | Worse than US |
|---|---|---|---|---|---|
| Preventable readmission within 30 days of leaving | US | 12,677 | 93 | 12,329 | 255 |
| | Indianapolis area | 87 | 0 | 85 | 2 |
| Discharged home or to the community | US | 11,394 | 2,610 | 7,624 | 1,160 |
| | Indianapolis area | 83 | 28 | 52 | 3 |

![Outcomes by star rating](results/stars_vs_outcomes.png)

**What it shows**

- **Readmission rates can't rank nursing facilities.** The typical facility's preventable-readmission
  rate has a 95% interval of about +/-3.4 points around a national median of 10.9%, so 97% of rated
  facilities are "no different from the national rate". In the Indianapolis area, none is better and 2
  are worse. A league table of readmission rates would mostly be ranking noise.
- **The two readmission measures CMS publishes barely agree** (Spearman 0.18 across 11,589 facilities):
  the claims-based "re-hospitalized during the stay" rate, which has no published interval, and the
  preventable-readmission rate after leaving. The area's lowest claims rate (5.3%) comes from 44
  stays, and CMS's interval-based measure calls the facility no different from the national rate.
- **Getting patients home is the outcome that separates facilities**, and the one star ratings track
  (Spearman +0.35 for overall stars, against -0.09 for preventable readmission). Nationally, the median
  facility returns 46% of patients home at 1 star and 58% at 5 stars.
- **Stars still aren't enough for a referral list.** 28 Indianapolis-area facilities are significantly
  better than the national rate at getting patients home, and 5 of them have only 1 or 2 stars. Of the
  48 rated 4 or 5 stars, 16 are significantly better, 22 are no different, and 1 is significantly worse.
- **One measure alone misleads.** A facility that ranks 3rd of 78 in the area on the claims
  re-hospitalization rate is rated significantly worse than the national rate at getting patients home.

Facility-by-facility table: [`results/facility_report.md`](results/facility_report.md) (CSV:
`results/facility_scorecard.csv`, written when you run it).

## How it works

```
diabetic_data.csv ─> clean, drop death/hospice ─> features (incl. Charlson, LACE) ─> split by patient
                                                                                       │
          rule of thumb · LACE · logistic regression · gradient-boosted trees  <───────┘
                     │
                     └─> readmissions reached at each call budget, bootstrap, calibration,
                         fairness audit, 5-split stability

NH_ProviderInfo + NH_QualityMsr_Claims + SNF QRP provider data ─> one row per facility
                     └─> what CMS can tell apart · stars vs outcomes · Indianapolis scorecard
```

- `src/readmit/data.py`: loads the UCI file (also straight from the zip), groups ICD-9 diagnoses,
  computes the Charlson index and LACE score, and maps discharge destinations from `IDS_mapping.csv`.
- `src/readmit/model.py`: the patient split and the four scorers. Logistic regression and the trees
  pick from a few settings on validation; the test set is used once.
- `src/readmit/evaluate.py`: call-budget metrics, paired bootstrap over patients, calibration,
  fairness table with 95% intervals, charts.
- `src/readmit/pipeline.py`: the full run and the multi-split stability check.
- `src/readmit/snf.py`: the facility data, CMS's comparisons, stars vs outcomes, the area scorecard.

## Run it

```bash
pip install -r requirements.txt
```

Download into `data/`:
1. The zip from [UCI](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
   (no need to unzip).
2. From [data.cms.gov nursing homes](https://data.cms.gov/provider-data/topics/nursing-homes):
   *Provider Information*, *Medicare Claims Quality Measures*, and *Skilled Nursing Facility Quality
   Reporting Program - Provider Data* (optional, but without it the scorecard falls back to the claims rate).

```bash
python scripts/readmission.py --data-dir data --stability 5   # about 3 minutes
python scripts/facilities.py --data-dir data                  # Indianapolis area
python scripts/facilities.py --data-dir data --state OH --counties Franklin --area-name "Columbus area"
```

Tests: `pip install -r requirements-dev.txt` then `python -m pytest`.

## Design decisions

- **Judge by readmissions reached at a fixed number of calls.** That's the decision a care team makes.
  AUROC is reported, but a model can win on AUROC and still not change who gets called.
- **Beat what's already in use.** LACE is the bar a hospital would compare against; the rule of thumb
  is what a busy team does without any score.
- **Race and sex stay out of the model** and are used only to audit it. Insurance stays in, because
  it's in the record a hospital would score; the audit shows what that does.
- **Repeat the study before believing a subgroup gap.** Intervals from one split cover sampling noise
  in the test set, not the noise from which patients happened to train the model.
- **Rank facilities only where the data can tell them apart.** CMS's own intervals decide; rates
  without intervals are shown, not ranked on.

## Limitations

- The hospital data is from 1999-2008, covers only patients with diabetes, and has no hospital
  identifier, social factors, or medications at discharge. The model shows the method; a hospital
  would retrain it on its own recent data.
- LACE here is approximated from what the data has: emergency visits in the past year (LACE uses 6
  months) and a Charlson index from only 3 diagnosis codes, which likely understates it.
- The two parts can't be linked patient by patient: the hospital data doesn't say which facility a
  patient went to, and CMS measure periods differ (2023-2026 depending on the measure).
- Facility outcomes are CMS's risk-adjusted rates; they adjust for patient mix but not perfectly.

## Data

Strack B. et al., *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000
Clinical Database Patient Records*, BioMed Research International, 2014; UCI Machine Learning
Repository (CC BY 4.0). CMS Provider Data Catalog, Nursing homes including rehab services (public
domain). Data files are downloaded by the user, not stored here.
