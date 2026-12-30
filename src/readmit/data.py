"""Load the UCI "Diabetes 130-US Hospitals" data and turn each hospital stay into model inputs.

The data (Strack et al., 2014) has 101,766 inpatient stays of patients with diabetes at 130 US
hospitals, 1999-2008, with whether the patient came back within 30 days. Raw quirks handled here:

* Missing values are written as "?" (and, in newer copies, A1C / glucose "None" became empty).
* The same patient can have many stays. Splits are done by patient elsewhere, never by stay.
* Stays that ended in death or hospice can't be followed by a readmission, so they're dropped.
* Diagnoses are ICD-9 codes ("250.83", "V57", "E909"); they're grouped into body systems and
  scored with the Charlson comorbidity index, which the LACE score needs.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd

UCI_PAGE = "https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008"

MEDICATIONS = [
    "metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
    "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
    "troglitazone", "tolazamide", "examide", "citoglipton", "insulin", "glyburide-metformin",
    "glipizide-metformin", "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

# discharge_disposition_id (IDS_mapping.csv)
DEATH_OR_HOSPICE = {11, 13, 14, 19, 20, 21}
DISCHARGE_GROUPS = {
    "home": {1},
    "home_health": {6, 8},
    "nursing_facility": {3, 15, 24},  # SNF, swing bed, Medicaid-certified nursing facility
    "other_facility": {2, 4, 5, 9, 12, 16, 17, 22, 23, 27, 28, 29, 30},
    "left_against_advice": {7},
}
# admission_source_id
ADMIT_SOURCE_GROUPS = {
    "emergency_room": {7},
    "referral": {1, 2, 3},
    "transfer": {4, 5, 6, 10, 18, 22, 25, 26},
}
# admission_type_id
ADMIT_TYPE = {1: "emergency", 2: "urgent", 3: "elective", 7: "trauma"}

AGE_MID = {f"[{10 * i}-{10 * (i + 1)})": 10 * i + 5 for i in range(10)}

# Model inputs. Race and sex are kept for the fairness audit but are NOT inputs.
NUMERIC = [
    "age_years", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
    "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses",
    "charlson", "lace", "meds_changed", "meds_used",
]
CATEGORICAL = [
    "admission_type", "admission_source", "discharge_group", "payer", "specialty",
    "diag_1_group", "diag_2_group", "diag_3_group", "a1c", "glucose", "insulin", "metformin",
    "change", "diabetes_med",
]


# ----------------------------------------------------------------------------- ICD-9


def _icd_number(code) -> float | None:
    """'250.83' -> 250.83; V and E codes (and missing) -> None."""
    if code is None or (isinstance(code, float) and np.isnan(code)):
        return None
    s = str(code).strip()
    if not s or s == "?" or s[0] in "VvEe":
        return None
    try:
        return float(s)
    except ValueError:
        return None


def diagnosis_group(code) -> str:
    """Body-system groups used by Strack et al. (2014)."""
    if code is None or str(code).strip() in ("", "?", "nan"):
        return "missing"
    x = _icd_number(code)
    if x is None:
        return "other"
    if 250 <= x < 251:
        return "diabetes"
    if 390 <= x < 460 or int(x) == 785:
        return "circulatory"
    if 460 <= x < 520 or int(x) == 786:
        return "respiratory"
    if 520 <= x < 580 or int(x) == 787:
        return "digestive"
    if 580 <= x < 630 or int(x) == 788:
        return "genitourinary"
    if 140 <= x < 240:
        return "neoplasms"
    if 710 <= x < 740:
        return "musculoskeletal"
    if 800 <= x < 1000:
        return "injury"
    return "other"


# Charlson comorbidity conditions as ICD-9 ranges (Deyo adaptation), with weights.
_CHARLSON = [
    ("mi", 1, [(410, 411), (412, 413)]),
    ("chf", 1, [(428, 429)]),
    ("pvd", 1, [(441, 442), (443.9, 443.91), (785.4, 785.41)]),
    ("cerebrovascular", 1, [(430, 439)]),
    ("dementia", 1, [(290, 291)]),
    ("pulmonary", 1, [(490, 506), (506.4, 506.5)]),
    ("rheumatic", 1, [(710.0, 710.1), (710.1, 710.2), (710.4, 710.5), (714.0, 714.3), (714.81, 714.82), (725, 726)]),
    ("ulcer", 1, [(531, 535)]),
    ("mild_liver", 1, [(571.2, 571.3), (571.4, 571.7)]),
    ("diabetes", 1, [(250.0, 250.4), (250.7, 250.8)]),
    ("diabetes_complicated", 2, [(250.4, 250.7)]),
    ("hemiplegia", 2, [(342, 343), (344.1, 344.2)]),
    ("renal", 2, [(582, 583), (583.0, 583.8), (585, 587), (588, 589)]),
    ("cancer", 2, [(140, 173), (174, 195.9), (200, 209)]),
    ("severe_liver", 3, [(456.0, 456.22), (572.2, 572.9)]),
    ("metastatic", 6, [(196, 200)]),
    ("aids", 6, [(42, 45)]),
]


def charlson_index(codes) -> int:
    """Charlson score from a stay's diagnosis codes (each condition counted once; the milder form of
    diabetes, liver disease and cancer is dropped when the severe form is present)."""
    found: dict[str, int] = {}
    for code in codes:
        x = _icd_number(code)
        if x is None:
            continue
        for name, weight, ranges in _CHARLSON:
            if any(lo <= x < hi for lo, hi in ranges):
                found[name] = weight
    if "diabetes_complicated" in found:
        found.pop("diabetes", None)
    if "severe_liver" in found:
        found.pop("mild_liver", None)
    if "metastatic" in found:
        found.pop("cancer", None)
    return int(sum(found.values()))


def lace_score(days, emergency_admit, charlson, ed_visits) -> np.ndarray:
    """LACE index (van Walraven et al., 2010), from the fields this data has.

    L: length of stay; A: acute (emergency) admission = 3; C: Charlson (4+ = 5 points);
    E: ED visits before the stay (the data counts the past year, LACE uses 6 months).
    Scores run 0-19; 10 and up is the usual "high risk" cut-off.
    """
    days = np.asarray(days, dtype=float)
    L = np.select([days < 1, days == 1, days == 2, days == 3, days <= 6, days <= 13], [0, 1, 2, 3, 4, 5], 7)
    A = np.where(np.asarray(emergency_admit, dtype=bool), 3, 0)
    c = np.asarray(charlson, dtype=float)
    C = np.where(c >= 4, 5, c)
    E = np.minimum(np.asarray(ed_visits, dtype=float), 4)
    return (L + A + C + E).astype(int)


# ----------------------------------------------------------------------------- loading


def _group(values: pd.Series, groups: dict[str, set], default: str = "unknown") -> pd.Series:
    lookup = {v: g for g, vs in groups.items() for v in vs}
    return values.map(lambda v: lookup.get(int(v), default) if pd.notna(v) else default)


def _open_stays(path: str):
    """diabetic_data.csv from a folder, the CSV itself, or the UCI zip (also a zip inside the zip)."""
    import glob
    import io
    import zipfile

    if os.path.isfile(path) and path.endswith(".csv"):
        return path
    if os.path.isdir(path):
        hits = sorted(glob.glob(os.path.join(path, "**", "diabetic_data.csv"), recursive=True))
        if hits:
            return hits[0]
        zips = sorted(glob.glob(os.path.join(path, "**", "*.zip"), recursive=True))
    else:
        zips = [path]

    def search(zf: zipfile.ZipFile):
        for name in zf.namelist():
            if name.endswith("diabetic_data.csv"):
                return io.BytesIO(zf.read(name))
        for name in zf.namelist():
            if name.endswith(".zip"):
                found = search(zipfile.ZipFile(io.BytesIO(zf.read(name))))
                if found is not None:
                    return found
        return None

    for z in zips:
        found = search(zipfile.ZipFile(z))
        if found is not None:
            return found
    raise FileNotFoundError(f"diabetic_data.csv not found in {path}. Download the zip from {UCI_PAGE}")


def load_stays(path: str) -> pd.DataFrame:
    """Read diabetic_data.csv and return one cleaned row per eligible stay with model inputs,
    the target ``readmit_30`` and the audit columns ``race``, ``sex``, ``age_band``, ``payer``."""
    raw = pd.read_csv(_open_stays(path), na_values=["?"], keep_default_na=True, low_memory=False)
    n_raw = len(raw)

    df = raw[~raw["discharge_disposition_id"].isin(DEATH_OR_HOSPICE)].copy()
    df = df[df["gender"].isin(["Male", "Female"])]
    out = pd.DataFrame(index=df.index)
    out["encounter_id"] = df["encounter_id"].astype("int64")
    out["patient_id"] = df["patient_nbr"].astype("int64")
    out["readmit_30"] = (df["readmitted"] == "<30").astype(int)
    out["readmit_any"] = (df["readmitted"].isin(["<30", ">30"])).astype(int)

    # audit columns
    out["race"] = df["race"].fillna("Unknown").astype(str)
    out["sex"] = df["gender"].astype(str)
    out["age_band"] = df["age"].astype(str)
    out["payer"] = df["payer_code"].fillna("unknown").astype(str)

    out["age_years"] = df["age"].map(AGE_MID).astype(float)
    for c in ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications",
              "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses"]:
        out[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(float)

    out["admission_type"] = df["admission_type_id"].map(lambda v: ADMIT_TYPE.get(int(v), "unknown") if pd.notna(v) else "unknown")
    out["admission_source"] = _group(df["admission_source_id"], ADMIT_SOURCE_GROUPS, "other")
    out["discharge_group"] = _group(df["discharge_disposition_id"], DISCHARGE_GROUPS, "unknown")

    spec = df["medical_specialty"].fillna("unknown").astype(str)
    top = spec[spec != "unknown"].value_counts().index[:15]
    out["specialty"] = spec.where(spec.isin(top) | (spec == "unknown"), "other")

    diags = df[["diag_1", "diag_2", "diag_3"]]
    for c in ["diag_1", "diag_2", "diag_3"]:
        out[f"{c}_group"] = diags[c].map(diagnosis_group)
    out["charlson"] = [charlson_index(row) for row in diags.itertuples(index=False)]
    emergency = (df["admission_type_id"] == 1) | (df["admission_source_id"] == 7)
    out["lace"] = lace_score(out["time_in_hospital"], emergency, out["charlson"], out["number_emergency"])

    out["a1c"] = df["A1Cresult"].fillna("not_tested").replace("None", "not_tested").astype(str)
    out["glucose"] = df["max_glu_serum"].fillna("not_tested").replace("None", "not_tested").astype(str)
    meds = df[[m for m in MEDICATIONS if m in df.columns]].fillna("No")
    out["meds_changed"] = meds.isin(["Up", "Down"]).sum(axis=1).astype(float)
    out["meds_used"] = (meds != "No").sum(axis=1).astype(float)
    out["insulin"] = df["insulin"].fillna("No").astype(str)
    out["metformin"] = df["metformin"].fillna("No").astype(str)
    out["change"] = df["change"].fillna("No").astype(str)
    out["diabetes_med"] = df["diabetesMed"].fillna("No").astype(str)

    out.attrs["n_raw"] = n_raw
    out.attrs["n_dropped_death_hospice"] = int(raw["discharge_disposition_id"].isin(DEATH_OR_HOSPICE).sum())
    return out.reset_index(drop=True)
