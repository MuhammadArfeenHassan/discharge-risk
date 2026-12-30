"""Fake data in the exact raw formats (UCI diabetic_data.csv, CMS nursing-home files), so the
pipeline and tests run without downloading anything. The numbers mean nothing; the formats match."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

from readmit.data import MEDICATIONS

ICD = ["250.83", "428", "414", "486", "V57", "E909", "585", "599", "715", "820", "174", "197", "?", "403", "496", "290"]


def make_stays_csv(path: str, n: int = 3000, seed: int = 0) -> str:
    rng = np.random.default_rng(seed)
    patients = rng.integers(1, int(n * 0.7), n)
    age = rng.choice([f"[{10 * i}-{10 * (i + 1)})" for i in range(2, 10)], n)
    prior_inpatient = rng.poisson(0.6, n)
    prior_ed = rng.poisson(0.2, n)
    days = rng.integers(1, 15, n)
    dispo = rng.choice([1, 1, 1, 6, 3, 22, 2, 7, 11, 13, 18], n)
    adm_type = rng.choice([1, 1, 2, 3, 5, 6], n)
    adm_src = rng.choice([7, 7, 1, 1, 4, 17], n)
    age_num = np.array([int(a[1]) for a in age])
    logit = -2.6 + 0.45 * prior_inpatient + 0.2 * prior_ed + 0.04 * days + 0.5 * (dispo == 3) + 0.05 * (age_num - 5)
    p = 1 / (1 + np.exp(-logit))
    u = rng.random(n)
    readmitted = np.where(u < p, "<30", np.where(u < p + 0.3, ">30", "NO"))
    df = pd.DataFrame({
        "encounter_id": np.arange(1000, 1000 + n) * 7,
        "patient_nbr": patients,
        "race": rng.choice(["Caucasian", "AfricanAmerican", "Hispanic", "Asian", "Other", "?"], n, p=[.70, .18, .03, .01, .03, .05]),
        "gender": rng.choice(["Female", "Male", "Unknown/Invalid"], n, p=[.53, .469, .001]),
        "age": age,
        "weight": "?",
        "admission_type_id": adm_type,
        "discharge_disposition_id": dispo,
        "admission_source_id": adm_src,
        "time_in_hospital": days,
        "payer_code": rng.choice(["MC", "MD", "HM", "BC", "SP", "?"], n),
        "medical_specialty": rng.choice(["InternalMedicine", "Cardiology", "Surgery-General", "Family/GeneralPractice", "?"], n),
        "num_lab_procedures": rng.integers(1, 100, n),
        "num_procedures": rng.integers(0, 6, n),
        "num_medications": rng.integers(1, 60, n),
        "number_outpatient": rng.poisson(0.3, n),
        "number_emergency": prior_ed,
        "number_inpatient": prior_inpatient,
        "diag_1": rng.choice(ICD, n), "diag_2": rng.choice(ICD, n), "diag_3": rng.choice(ICD, n),
        "number_diagnoses": rng.integers(1, 16, n),
        "max_glu_serum": rng.choice(["None", ">200", ">300", "Norm"], n),
        "A1Cresult": rng.choice(["None", ">7", ">8", "Norm"], n),
    })
    for m in MEDICATIONS:
        df[m] = rng.choice(["No", "Steady", "Up", "Down"], n, p=[.8, .14, .03, .03])
    df["change"] = rng.choice(["No", "Ch"], n)
    df["diabetesMed"] = rng.choice(["Yes", "No"], n, p=[.77, .23])
    df["readmitted"] = readmitted
    df.to_csv(path, index=False)
    return path


INDY = ["MARION", "HAMILTON", "HENDRICKS", "JOHNSON"]


def make_cms_files(data_dir: str, n: int = 400, seed: int = 0, with_qrp: bool = True) -> tuple[str, str]:
    """Provider Information + Medicare Claims Quality Measures, with CMS's column headers."""
    rng = np.random.default_rng(seed)
    ccn = [f"{rng.integers(10, 99)}{i:04d}" for i in range(n)]
    state = rng.choice(["IN", "OH", "IL", "CA"], n, p=[.3, .3, .2, .2])
    county = np.where(state == "IN", rng.choice(INDY + ["ALLEN", "LAKE"], n), "OTHER")
    staffing = rng.normal(3.8, 0.6, n).clip(2, 7)
    overall = rng.integers(1, 6, n)
    prov = pd.DataFrame({
        "CMS Certification Number (CCN)": ccn,
        "Provider Name": [f"FACILITY {i}" for i in range(n)],
        "Provider Address": [f"{i} MAIN ST" for i in range(n)],
        "City/Town": np.where(county == "MARION", "INDIANAPOLIS", "SOMEWHERE"),
        "State": state,
        "ZIP Code": rng.integers(46000, 46999, n),
        "County/Parish": [c.title() for c in county],
        "Number of Certified Beds": rng.integers(30, 250, n),
        "Average Number of Residents per Day": rng.integers(20, 200, n).astype(float),
        "Ownership Type": rng.choice(["For profit - Corporation", "Non profit - Corporation", "Government - County"], n),
        "Overall Rating": overall.astype(float),
        "Health Inspection Rating": rng.integers(1, 6, n).astype(float),
        "QM Rating": rng.integers(1, 6, n).astype(float),
        "Staffing Rating": rng.integers(1, 6, n).astype(float),
        "Reported Total Nurse Staffing Hours per Resident per Day": staffing,
        "Reported RN Staffing Hours per Resident per Day": (staffing * 0.2).round(3),
        "Adjusted Total Nurse Staffing Hours per Resident per Day": staffing * 0.98,
        "Adjusted RN Staffing Hours per Resident per Day": (staffing * 0.19).round(3),
    })
    prov.loc[rng.random(n) < 0.05, "Overall Rating"] = np.nan

    measures = [
        (521, "Percentage of short-stay residents who were re-hospitalized after a nursing home admission", "Short Stay", 22, 5),
        (522, "Percentage of short-stay residents who had an outpatient emergency department visit", "Short Stay", 11, 4),
        (551, "Number of hospitalizations per 1000 long-stay resident days", "Long Stay", 1.7, 0.5),
        (552, "Number of outpatient emergency department visits per 1000 long-stay resident days", "Long Stay", 1.2, 0.5),
    ]
    rows = []
    for i in range(n):
        for code, desc, rtype, mean, sd in measures:
            adj = max(0.0, rng.normal(mean - 0.6 * (overall[i] - 3), sd))
            missing = rng.random() < 0.08
            rows.append({
                "CMS Certification Number (CCN)": ccn[i], "Provider Name": f"FACILITY {i}", "Provider Address": f"{i} MAIN ST",
                "City/Town": "X", "State": state[i], "ZIP Code": 46000, "Measure Code": code, "Measure Description": desc,
                "Resident type": rtype,
                "Adjusted Score": np.nan if missing else round(adj, 6),
                "Observed Score": np.nan if missing else round(adj * rng.uniform(0.8, 1.2), 6),
                "Expected Score": np.nan if missing else round(mean, 6),
                "Footnote for the Measure Score": "9" if missing else np.nan,
                "Used in Quality Measure Five Star Rating": "Y", "Measure Period": "20250101-20251231",
                "Location": "X", "Processing Date": "2026-12-01",
            })
    claims = pd.DataFrame(rows)
    p1 = os.path.join(data_dir, "NH_ProviderInfo_Dec2026.csv")
    p2 = os.path.join(data_dir, "NH_QualityMsr_Claims_Dec2026.csv")
    prov.to_csv(p1, index=False)
    claims.to_csv(p2, index=False)
    if with_qrp:
        qrp_rows = []
        for i in range(n):
            stays = int(rng.integers(5, 300))
            for prefix, mean, half in (("S_004_01_PPR_PD", 11.0, 3.4), ("S_005_02_DTC", 52 + 3 * (overall[i] - 3), 10.0)):
                rate = rng.normal(mean, 2.5)
                if stays < 25:
                    cat, vals = "Number of Cases Too Small", {}
                else:
                    lo, hi = rate - half, rate + half
                    ref = 11.0 if prefix.startswith("S_004") else 52.0
                    if hi < ref:
                        cat = "Better than the National Rate" if prefix.startswith("S_004") else "Worse than the National Rate"
                    elif lo > ref:
                        cat = "Worse than the National Rate" if prefix.startswith("S_004") else "Better than the National Rate"
                    else:
                        cat = "No Different than the National Rate"
                    vals = {"RSRR" if prefix.startswith("S_004") else "RS_RATE": rate,
                            "RSRR_2_5" if prefix.startswith("S_004") else "RS_RATE_2_5": lo,
                            "RSRR_97_5" if prefix.startswith("S_004") else "RS_RATE_97_5": hi}
                vals["VOLUME"] = stays
                vals["COMP_PERF"] = cat
                for suffix, v in vals.items():
                    qrp_rows.append({"CMS Certification Number (CCN)": ccn[i], "Provider Name": f"FACILITY {i}",
                                     "Measure Code": f"{prefix}_{suffix}",
                                     "Score": f"{v:.2f}" if isinstance(v, float) else str(v), "Footnote": "-"})
                if not vals.get("RSRR") and not vals.get("RS_RATE"):
                    qrp_rows.append({"CMS Certification Number (CCN)": ccn[i], "Provider Name": f"FACILITY {i}",
                                     "Measure Code": f"{prefix}_{'RSRR' if prefix.startswith('S_004') else 'RS_RATE'}",
                                     "Score": "Not Available", "Footnote": "9"})
        pd.DataFrame(qrp_rows).to_csv(os.path.join(data_dir, "Skilled_Nursing_Facility_Quality_Reporting_Program_Provider_Data_Dec2026.csv"), index=False)
    return p1, p2
