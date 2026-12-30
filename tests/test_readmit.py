import io
import os
import zipfile

import numpy as np
import pandas as pd
import pytest

from readmit.data import charlson_index, diagnosis_group, lace_score, load_stays
from readmit.evaluate import called, calibration, capacity_table, fairness_table, paired_bootstrap
from readmit.model import split_by_patient
from synthetic import make_cms_files, make_stays_csv


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = str(tmp_path_factory.mktemp("data"))
    make_stays_csv(os.path.join(d, "diabetic_data.csv"), n=4000, seed=1)
    make_cms_files(d, n=300, seed=1)
    return d


@pytest.fixture(scope="module")
def stays(data_dir):
    return load_stays(data_dir)


def test_clinical_scores_match_hand_calculation():
    # CHF 1 + renal 2 + diabetes with complications 2 (plain diabetes not double counted)
    assert charlson_index(["428", "585", "250.4"]) == 5
    assert charlson_index(["197", "174"]) == 6  # metastatic replaces the primary cancer
    assert charlson_index(["V57", "?", None]) == 0
    # LACE: L (0 d -> 0, 1 -> 1, 5 -> 4, 20 -> 7) + A (3 if emergency) + C (4+ -> 5) + E (capped at 4)
    assert list(lace_score([0, 1, 5, 20], [1, 0, 1, 0], [0, 2, 5, 1], [0, 1, 6, 2])) == [3, 4, 16, 10]
    assert [diagnosis_group(c) for c in ["250.83", "428", "V57", "?", "786", "820"]] == [
        "diabetes", "circulatory", "other", "missing", "respiratory", "injury"]


def test_loader_drops_deaths_and_reads_the_uci_zip(data_dir, stays, tmp_path):
    raw = pd.read_csv(os.path.join(data_dir, "diabetic_data.csv"))
    ended = raw["discharge_disposition_id"].isin({11, 13, 14, 19, 20, 21}) | ~raw["gender"].isin(["Male", "Female"])
    assert len(stays) == int((~ended).sum())
    assert stays["readmit_30"].sum() == int((raw.loc[~ended, "readmitted"] == "<30").sum())
    assert set(stays["discharge_group"]) <= {"home", "home_health", "nursing_facility", "other_facility",
                                             "left_against_advice", "unknown"}
    assert stays["race"].isna().sum() == 0 and "Unknown" in set(stays["race"])  # "?" kept as a group

    inner = io.BytesIO()
    with zipfile.ZipFile(inner, "w") as z:
        z.write(os.path.join(data_dir, "diabetic_data.csv"), "dataset_diabetes/diabetic_data.csv")
    with zipfile.ZipFile(tmp_path / "uci.zip", "w") as z:
        z.writestr("dataset_diabetes.zip", inner.getvalue())
    assert len(load_stays(str(tmp_path))) == len(stays)


def test_split_keeps_each_patient_on_one_side(stays):
    s = split_by_patient(stays, seed=3)
    a, b, c = (set(x["patient_id"]) for x in (s.train, s.valid, s.test))
    assert not (a & b or a & c or b & c)
    assert len(s.train) + len(s.valid) + len(s.test) == len(stays)
    assert 0.5 < len(a) / len(a | b | c) < 0.7


def test_call_budget_metrics():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    s = np.array([.9, .8, .7, .6, .5, .4, .3, .2, .1, .05])
    assert called(s, 0.3).sum() == 3 and called(s, 0.3)[:3].all()
    t = capacity_table(y, {"m": s}, budgets=(0.3,)).iloc[0]
    assert t.readmissions_reached == 2 and t.recall == pytest.approx(2 / 3) and t.precision == pytest.approx(2 / 3)
    assert t.lift == pytest.approx((2 / 3) / 0.3)

    rng = np.random.default_rng(0)
    p = rng.uniform(0.02, 0.6, 20000)
    yy = (rng.random(20000) < p).astype(int)  # perfectly calibrated by construction
    cal = calibration(yy, p)
    assert cal["slope"] == pytest.approx(1.0, abs=0.1)
    assert cal["mean_predicted"] == pytest.approx(cal["observed"], abs=0.01)

    groups = np.arange(len(yy[:2000]))
    d = paired_bootstrap(yy[:2000], p[:2000], p[:2000], groups, n_boot=50)
    assert all(v == (0.0, 0.0, 0.0) for v in d.values())


def test_fairness_table_covers_every_group(stays):
    p = np.random.default_rng(0).random(len(stays))
    f = fairness_table(stays, p, budget=0.2, min_n=100)
    assert set(f["attribute"]) == {"age", "race", "sex", "insurance"}
    for attr, g in f.groupby("attribute"):
        assert g["stays"].sum() == len(stays)
    assert f.loc[f["stays"] < 100, "auroc"].isna().all()


def test_readmission_pipeline_end_to_end(data_dir, tmp_path):
    from readmit.pipeline import run

    out = str(tmp_path / "out")
    r = run(data_dir, out, seed=0)
    report = open(os.path.join(out, "readmission_report.md"), encoding="utf-8").read()
    for section in ("Calling a fixed share", "Is the gain real?", "Calibration", "Fairness audit", "Where patients went"):
        assert section in report
    for f in ("capacity_curve.png", "calibration.png", "test_predictions.csv"):
        assert os.path.getsize(os.path.join(out, f)) > 0
    preds = pd.read_csv(os.path.join(out, "test_predictions.csv"))
    assert {"score_lace", "score_logistic", "score_boosting", "score_prior_stays"} <= set(preds.columns)
    assert r["best"] in ("logistic", "boosting")


def test_facility_scorecard(data_dir, tmp_path):
    from readmit.snf import area_scorecard, distinguishable, load_facilities, run

    fac = load_facilities(data_dir)
    assert fac["ccn"].str.len().eq(6).all()
    assert fac["rehospitalized_pct"].notna().mean() > 0.8 and fac["longstay_er_per_1000"].notna().any()
    # lower re-hospitalization -> higher US percentile (more facilities do worse)
    d = fac.dropna(subset=["rehospitalized_pct"]).sort_values("rehospitalized_pct")
    assert d["rehospitalized_pct_us_pctile"].iloc[0] > d["rehospitalized_pct_us_pctile"].iloc[-1]

    # CMS QRP measures: "Not Available" becomes missing, categories are normalised
    assert set(fac["home_vs_us"]) <= {"better", "worse", "no different", "too few stays"}
    assert fac.loc[fac["home_vs_us"] == "too few stays", "home_rate"].isna().all()
    rated = fac.dropna(subset=["home_lo", "home_rate", "home_hi"])
    assert len(rated) > 0 and ((rated["home_lo"] <= rated["home_rate"]) & (rated["home_rate"] <= rated["home_hi"])).all()
    dist = distinguishable(fac)
    for r in dist.itertuples():
        assert r.rated + r.too_few == len(fac) and r.better + r.worse + r.no_different == r.rated

    area = area_scorecard(fac, "IN", ["Marion", "Hamilton"])
    assert set(area["county"]) <= {"Marion", "Hamilton"} and len(area) > 0
    order = area["home_vs_us"].map({"better": 0, "no different": 1, "worse": 2, "too few stays": 3})
    assert order.is_monotonic_increasing  # facilities CMS rates better come first

    out = str(tmp_path / "fac")
    run(data_dir, out)
    report = open(os.path.join(out, "facility_report.md"), encoding="utf-8").read()
    for section in ("Which differences are real?", "What families see vs. outcomes", "Indianapolis area: facilities"):
        assert section in report
    assert os.path.getsize(os.path.join(out, "stars_vs_outcomes.png")) > 0


def test_facility_scorecard_without_qrp_file(tmp_path):
    from readmit.snf import area_scorecard, load_facilities, run

    make_cms_files(str(tmp_path), n=200, seed=2, with_qrp=False)
    fac = load_facilities(str(tmp_path))
    assert "home_vs_us" not in fac.columns
    area = area_scorecard(fac, "IN", None)
    assert area["rehospitalized_pct"].dropna().is_monotonic_increasing
    run(str(tmp_path), str(tmp_path / "out"), counties=None, area_name="Indiana")
    assert "Indiana: facilities" in open(tmp_path / "out" / "facility_report.md", encoding="utf-8").read()


def test_facility_loader_rejects_ambiguous_measures(data_dir, tmp_path):
    from readmit.snf import load_facilities

    claims = pd.read_csv(next(os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.startswith("NH_QualityMsr")),
                         dtype=str)
    extra = claims[claims["Measure Code"] == "521"].copy()
    extra["Measure Description"] = "Percentage of short-stay residents who were hospitalized within 7 days"
    pd.concat([claims, extra]).to_csv(tmp_path / "NH_QualityMsr_Claims_X.csv", index=False)
    prov = next(f for f in os.listdir(data_dir) if f.startswith("NH_ProviderInfo"))
    pd.read_csv(os.path.join(data_dir, prov), dtype=str).to_csv(tmp_path / prov, index=False)
    with pytest.raises(ValueError, match="Several claims measures matched"):
        load_facilities(str(tmp_path))


def test_stability_across_splits(data_dir, tmp_path):
    from readmit.pipeline import stability

    r = stability(data_dir, str(tmp_path), seeds=(0, 1), budget=0.2)
    assert set(r["head"]["seed"]) == {0, 1} and len(r["head"]) == 8  # 4 scorers x 2 splits
    g = r["groups"]
    assert set(g["consistent"]) <= {"always below", "always above", "mixed"}
    row = g.iloc[0]
    assert row.gap_min <= row.gap_mean <= row.gap_max
    assert "Fairness across splits" in open(tmp_path / "stability_report.md", encoding="utf-8").read()
