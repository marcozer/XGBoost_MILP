"""Interactive BEST-performer risk explorer for the XGBoost model.

Authors: Marc-Anthony Chouillard, Clément Pastier
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Tuple, Any

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Columns excluded during model training
EXCLUDE_COLS: List[str] = [
    "Optimal_ideal_outcome",
    "Best_performers",
    "ISGPS_Grade",
    "Any_Hemorrhage",
    "Any_Bile_Leakage",
    "Any_POPF",
    "Re_operation_anycause",
    "Readmission",
    "Mortality",
    "LOS",
    "Any_SSI",
    "Any_organ_SSI",
    "Any_POPF_Bile_SSI",
]

MISSING_SUFFIX = "_missing"

# Configuration of the user interface for each feature
FEATURE_DEFINITIONS: Dict[str, List[Dict[str, Any]]] = {
    "Clinical background": [
        {
            "column": "Center_type",
            "label": "Center type",
            "type": "select",
            "options": [
                "Peripheral hospital",
                "University hospital",
                "Private non-profit hospital",
                "Private hospital",
            ],
            "default": "University hospital",
            "value_map": {
                "Peripheral hospital": "CHG",
                "University hospital": "CHU",
                "Private non-profit hospital": "ESPIC",
                "Private hospital": "LIB",
            },
            "help": "Institution category"
        },
        {
            "column": "Age",
            "label": "Age",
            "type": "slider",
            "min": 18,
            "max": 90,
            "default": 60,
            "step": 1,
            "help": "Patient age in years"
        },
        {
            "column": "Men",
            "label": "Male",
            "type": "checkbox",
            "default": False,
            "help": "Tick for male patients"
        },
        {
            "column": "BMI",
            "label": "BMI",
            "type": "slider",
            "min": 15.0,
            "max": 50.0,
            "default": 25.0,
            "step": 0.1,
            "help": "Body Mass Index"
        },
        {
            "column": "ASA",
            "label": "ASA",
            "type": "radio",
            "options": ["1", "2", "3", "4"],
            "default": "2",
            "help": "ASA classification"
        },
        {
            "column": "Dependant_OMS",
            "label": "Dependent OMS",
            "type": "checkbox",
            "default": False,
            "help": "Dependent functional status"
        },
        {
            "column": "Laparotomy_history",
            "label": "Prior laparotomy",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Past_surgical_history",
            "label": "Past surgical history",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "No_antiplatelet_agent",
            "label": "No antiplatelet agent",
            "type": "checkbox",
            "default": True
        },
        {
            "column": "No_anticoagulant_agent",
            "label": "No anticoagulant agent",
            "type": "checkbox",
            "default": True
        },
        {
            "column": "Steroids",
            "label": "Chronic steroids",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Diabetes_mellitus",
            "label": "Diabetes",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Chronic_kidney_disease",
            "label": "Chronic kidney disease",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Cardiac_history",
            "label": "Cardiac history",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Arterial_hypertension",
            "label": "Arterial hypertension",
            "type": "checkbox",
            "default": True
        },
        {
            "column": "Chronic_obstructive_pulmonary_disease",
            "label": "COPD",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Hepatocellular_insufficiency",
            "label": "Hepatic insufficiency",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Chronic_calcifying_pancreatitis",
            "label": "Chronic calcifying pancreatitis",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Clinical_presentation",
            "label": "Clinical presentation",
            "type": "select",
            "options": [
                "diabetes", "diarrhea", "fever", "haemorrhage", "hypoglycaemia",
                "incidentaloma", "jaundice", "pain", "pancreatitis",
                "poor general condition", "pulmonary embolism", "trauma"
            ],
            "default": "incidentaloma"
        },
        {
            "column": "Neoadjuvant_treatment",
            "label": "Neoadjuvant treatment",
            "type": "select",
            "options": ["none", "chemotherapy", "chemoradiotherapy"],
            "default": "none"
        },
        {
            "column": "pancreatic_texture",
            "label": "Pancreatic texture",
            "type": "radio",
            "options": ["hard", "soft"],
            "default": "hard"
        },
    ],
    "Histology and staging": [
        {
            "column": "Anatomical_pathology",
            "label": "Anatomical pathology",
            "type": "select",
            "options": [
                "auto immune pancreatitis", "carcinoma", "chronic pancreatitis",
                "ductal adenocarcinoma", "IPMN", "metastasis", "mucinous cystadenoma",
                "neuro endocrine tumor", "none", "other", "pseudocyst",
                "serous cystadenoma", "solid pseudopapillary neoplasm"
            ],
            "default": "neuro endocrine tumor"
        },
        {
            "column": "Tumor_size_mm",
            "label": "Tumor size (mm)",
            "type": "slider",
            "min": 0,
            "max": 150,
            "default": 35,
            "step": 1
        },
        {
            "column": "Preoperative_biopsy",
            "label": "Preoperative biopsy",
            "type": "select",
            "options": ["none", "percutaneous biopsy", "EUS-guided biopsy"],
            "default": "none"
        },
        {
            "column": "Center_MIP_mean",
            "label": "Center MIP mean",
            "type": "slider",
            "min": 0,
            "max": 40,
            "default": 10,
            "step": 1,
            "help": "Average minimally invasive pancreatectomies per year"
        },
        {
            "column": "Pancreatic_section_level",
            "label": "Pancreatic section level (left-sided anatomy)",
            "type": "select",
            "options": ["head", "neck", "body tail"],
            "default": "neck"
        }
    ],
    "Operative plan": [
        {
            "column": "LDP_modalities ",
            "label": "Left pancreatectomy modality",
            "type": "select",
            "options": ["Warshaw", "Kimura", "Left splenopancreatectomy"],
            "default": "Left splenopancreatectomy",
            "value_map": {
                "Warshaw": "warshaw",
                "Kimura": "kimura",
                "Left splenopancreatectomy": "distal_splenopancreatectomy",
            },
        },
        {
            "column": "Robotic_assisted",
            "label": "Robotic assisted",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Hand_assisted_procedure",
            "label": "Hand assisted",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Conversion_to_laparotomy",
            "label": "Conversion to laparotomy",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Pancreatic_approach",
            "label": "Pancreatic approach",
            "type": "select",
            "options": ["gastrocolic ligament dissection", "coloepiploic dissection"],
            "default": "gastrocolic ligament dissection"
        },
        {
            "column": "Gastric_hanging",
            "label": "Gastric hanging",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Specimen_extraction_scar",
            "label": "Specimen extraction scar",
            "type": "select",
            "options": ["pfannenstiel", "trocar site enlargement", "other laparotomy"],
            "default": "pfannenstiel"
        },
        {
            "column": "RAMPS",
            "label": "RAMPS",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Mesentericoportal_axis_resection",
            "label": "Mesentericoportal axis resection",
            "type": "checkbox",
            "default": False
        }
    ],
    "Intraoperative course": [
        {
            "column": "Panned_splenectomy",
            "label": "Planned splenectomy",
            "type": "checkbox",
            "default": True
        },
        {
            "column": "Operative_duration",
            "label": "Operative duration (min)",
            "type": "slider",
            "min": 60,
            "max": 720,
            "default": 210,
            "step": 5,
            "help": "Cohort bounds: observed values ranged from 60 to 720 minutes."
        },
        {
            "column": "Blood_loss",
            "label": "Blood loss (mL)",
            "type": "slider",
            "min": 0,
            "max": 8000,
            "default": 200,
            "step": 10,
            "help": "Cohort bounds: observed values ranged from 20 to 8000 mL."
        },
        {
            "column": "Blood_transfusion",
            "label": "Blood transfusion (units)",
            "type": "slider",
            "min": 0,
            "max": 10,
            "default": 0,
            "step": 1
        },
        {
            "column": "Drainage_modalities",
            "label": "Drainage modality",
            "type": "select",
            "options": ["No drainage", "Passive", "Active"],
            "default": "Passive",
            "value_map": {
                "No drainage": "0",
                "Passive": "passive",
                "Active": "active",
            },
        },
        {
            "column": "Cholecystectomy",
            "label": "Cholecystectomy",
            "type": "checkbox",
            "default": False
        },
        {
            "column": "Multivisceral_resection",
            "label": "Multivisceral resection",
            "type": "checkbox",
            "default": False
        }
    ]
}


class FittedImputer:
    """Iterative imputation with parameters fitted once on the training cohort.

    The parameters (medians and regression coefficients) are stored with the
    model, so the app does not need the patient-level data.
    """

    def __init__(self, path: Path) -> None:
        with np.load(path) as params:
            self.medians = params["medians"]
            self.features = params["feature"]
            self.coefficients = params["coefficients"]
            self.intercepts = params["intercepts"]

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        values = X.to_numpy(dtype=float)
        missing = np.isnan(values)
        filled = np.where(missing, self.medians, values)
        for feature, coefficients, intercept in zip(self.features, self.coefficients, self.intercepts):
            rows = missing[:, feature]
            if rows.any():
                filled[rows, feature] = filled[rows] @ coefficients + intercept
        return filled


@st.cache_resource
def load_artifacts() -> Tuple[object, object | None, pd.DataFrame, FittedImputer, Dict[str, List[str]], Dict]:
    """Load trained model, fitted imputer, and metadata.

    This function is cached to avoid reloading files from disk on every rerun.
    """
    base_dir = Path(__file__).resolve().parent
    artifacts_dir = base_dir / "results" / "production_imputed"

    model_path = artifacts_dir / "models" / "final_model.pkl"
    calibrator_path = artifacts_dir / "models" / "final_calibrator.pkl"
    mappings_path = artifacts_dir / "results" / "feature_mappings.csv"
    imputer_path = artifacts_dir / "models" / "imputer_parameters.npz"
    columns_path = artifacts_dir / "results" / "pipeline_columns.json"
    metrics_path = artifacts_dir / "results" / "metrics.json"

    model = joblib.load(model_path)
    calibrator = joblib.load(calibrator_path) if calibrator_path.exists() else None
    feature_mappings = pd.read_csv(mappings_path)
    imputer = FittedImputer(imputer_path)
    with open(columns_path, "r", encoding="utf-8") as fh:
        columns = json.load(fh)
    with open(metrics_path, "r", encoding="utf-8") as fh:
        metrics = json.load(fh)

    return model, calibrator, feature_mappings, imputer, columns, metrics


def build_mapping_dict(feature_mappings: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    mapping: Dict[str, Dict[str, float]] = {}
    for feat, group in feature_mappings.groupby("Feature"):
        mapping[feat] = {
            row.Original_Label: float(row.Encoded_Value)
            for row in group.itertuples()
            if pd.notna(row.Original_Label)
        }
    return mapping


def determine_feature_columns(df: pd.DataFrame) -> List[str]:
    return [col for col in df.columns if col not in EXCLUDE_COLS]


def prepare_features(
    df: pd.DataFrame,
    feature_mappings: Dict[str, Dict[str, float]],
    missing_threshold: float,
    model_columns: Iterable[str] | None,
    indicator_columns: Iterable[str] | None,
) -> Tuple[pd.DataFrame, List[str]]:
    columns = determine_feature_columns(df)
    X = df[columns].copy()

    for col in X.columns:
        if col in feature_mappings:
            mapping = feature_mappings[col]
            X[col] = X[col].map(mapping)
        else:
            X[col] = pd.to_numeric(X[col], errors="coerce")

    derived_indicators: List[str] = []
    if indicator_columns is None:
        for col in list(X.columns):
            missing_rate = X[col].isna().mean()
            if missing_rate > missing_threshold:
                indicator = f"{col}{MISSING_SUFFIX}"
                X[indicator] = X[col].isna().astype(float)
                derived_indicators.append(indicator)
    else:
        for indicator in indicator_columns:
            base = indicator[:-len(MISSING_SUFFIX)]
            if base in X.columns:
                X[indicator] = X[base].isna().astype(float)
            else:
                X[indicator] = 0.0

    X = X.replace(-1, np.nan)

    if model_columns is not None:
        for col in model_columns:
            if col not in X.columns:
                X[col] = 0.0
        X = X.loc[:, list(model_columns)]

    X = X.apply(pd.to_numeric, errors="coerce")

    return X, derived_indicators


def render_widget(feature: Dict[str, Any]):
    label = feature["label"]
    kind = feature["type"]
    help_text = feature.get("help")

    if kind == "slider":
        return st.slider(
            label,
            min_value=feature["min"],
            max_value=feature["max"],
            value=feature["default"],
            step=feature["step"],
            help=help_text
        )
    if kind == "checkbox":
        return st.checkbox(label, value=feature["default"], help=help_text)
    if kind == "select":
        options = feature["options"]
        index = options.index(feature["default"])
        return st.selectbox(label, options=options, index=index, help=help_text)
    if kind == "radio":
        options = feature["options"]
        index = options.index(feature["default"])
        return st.radio(label, options=options, index=index, help=help_text)
    return st.text_input(label, value=feature.get("default", ""), help=help_text)


def collect_user_inputs() -> Dict[str, Any]:
    inputs: Dict[str, Any] = {}
    for section, features in FEATURE_DEFINITIONS.items():
        st.subheader(section)
        columns = st.columns(min(3, len(features)))
        for idx, feature in enumerate(features):
            column_slot = columns[idx % len(columns)]
            with column_slot:
                inputs[feature["column"]] = render_widget(feature)
    return inputs


def preprocess_user_inputs(inputs: Dict[str, Any], feature_columns: List[str]) -> pd.DataFrame:
    record: Dict[str, Any] = {}
    value_maps = {
        feature["column"]: feature.get("value_map", {})
        for features in FEATURE_DEFINITIONS.values()
        for feature in features
    }

    for column, value in inputs.items():
        record[column] = value_maps.get(column, {}).get(value, value)

    # Handle explicit missing indicators
    missing_pairs = [
        ("pancreatic_texture_missing", "pancreatic_texture"),
        ("Blood_loss_missing", "Blood_loss"),
        ("Blood_transfusion_missing", "Blood_transfusion"),
    ]
    for indicator, base in missing_pairs:
        flag = record.get(indicator, 0)
        flag_numeric = 1.0 if isinstance(flag, bool) and flag else float(flag)
        if flag_numeric >= 1.0:
            record[indicator] = 1.0
            record[base] = np.nan
        else:
            record[indicator] = 0.0

    for column, value in list(record.items()):
        if isinstance(value, bool):
            record[column] = 1.0 if value else 0.0

    df = pd.DataFrame([record])
    for col in feature_columns:
        if col not in df.columns:
            df[col] = np.nan
    return df


def predict_probabilities(
    df: pd.DataFrame,
    *,
    model,
    calibrator,
    imputer,
    model_columns: List[str],
    mapping_dict: Dict[str, Dict[str, float]],
    indicator_columns: Iterable[str],
    missing_threshold: float = 0.10,
) -> Tuple[np.ndarray, np.ndarray]:
    X_prepared, _ = prepare_features(
        df,
        feature_mappings=mapping_dict,
        missing_threshold=missing_threshold,
        model_columns=model_columns,
        indicator_columns=indicator_columns,
    )

    X_imputed = imputer.transform(X_prepared)
    X_imputed_df = pd.DataFrame(X_imputed, columns=model_columns)

    probabilities = model.predict_proba(X_imputed_df)[:, 1]
    calibrated = calibrator.transform(probabilities) if calibrator is not None else probabilities
    return probabilities, calibrated


def render_predictions(raw: np.ndarray, calibrated: np.ndarray) -> None:
    st.success("Prediction complete")
    st.metric("BEST Performer Probability", f"{calibrated[0]:.1%}")
    st.caption("This probability is calibrated using Platt scaling from the production pipeline.")


def main() -> None:
    st.set_page_config(page_title="BEST Performer Risk Explorer", layout="wide")
    st.title("Best Performer Predictor after Mini-Invasive Left Pancreatectomy")
    st.write(
            "Prediction of the composite outcome : absence of mortality, severe complications (Clavien-Dindo ≥3), postoperative pancreatic fistula (ISGPS grade B/C), reoperation, readmission, and length of stay ≤ 25th percentile using the published XGBoost model based on the French multicentric cohort of the AFC (Association Française de Chirurgie)"
    )

    # Load pipeline with a spinner for first-time loading
    with st.spinner("Loading model and preprocessing artifacts..."):
        artifacts = initialise_pipeline()

    model = artifacts["model"]
    calibrator = artifacts["calibrator"]
    imputer = artifacts["imputer"]
    model_columns = artifacts["model_columns"]
    mapping_dict = artifacts["mapping_dict"]
    indicator_columns = artifacts["indicator_columns"]
    feature_columns = artifacts["feature_columns"]
    metrics = artifacts["metrics"]

    inputs = collect_user_inputs()

    if st.button("Compute probability", type="primary"):
        user_df = preprocess_user_inputs(inputs, feature_columns)
        raw, calibrated = predict_probabilities(
            user_df,
            model=model,
            calibrator=calibrator,
            imputer=imputer,
            model_columns=model_columns,
            mapping_dict=mapping_dict,
            indicator_columns=indicator_columns,
        )
        render_predictions(raw, calibrated)

        with st.expander("Submitted values"):
            st.dataframe(user_df)

    # Sidebar with model information
    st.sidebar.header("About")
    st.sidebar.markdown(
        "This tool provides risk prediction for achieving BEST (optimal) postoperative performance "
        "following minimally invasive pancreatic surgery."
    )

    st.sidebar.markdown("### Model Performance")
    overall_metrics = metrics.get("overall", {})
    st.sidebar.metric("AUC (Calibrated)", f"{overall_metrics.get('calibrated_auc', 0):.3f}")
    st.sidebar.metric("Brier Score", f"{overall_metrics.get('calibrated_brier', 0):.3f}")
    st.sidebar.metric("Expected Calibration Error", f"{overall_metrics.get('calibrated_ece', 0):.3f}")

    st.sidebar.markdown(f"**Training samples:** {metrics.get('n_samples', 'N/A')}")
    st.sidebar.markdown(f"**Features:** {metrics.get('n_features', 'N/A')}")
    st.sidebar.markdown(f"**Method:** {metrics.get('method', 'N/A')}")

    st.sidebar.markdown("### Usage Notes")
    st.sidebar.markdown(
        "- Predictions use the production XGBoost model with Platt scaling calibration\n"
        "- Use predictions as decision support alongside clinical judgement"
    )

    st.sidebar.markdown("Built by Clément Pastier and Marc-Anthony Chouillard for the **Association Française de Chirurgie**")
    st.sidebar.markdown(
        "Learn more about the AFC: [www.association-francaise-chirurgie.fr](https://www.association-francaise-chirurgie.fr)"
    )


@st.cache_resource
def initialise_pipeline():
    """Load and cache all model artifacts and fitted preprocessors.

    This function is cached to avoid reloading models on every Streamlit rerun.
    """
    model, calibrator, feature_mapping_df, imputer, columns, metrics = load_artifacts()

    mapping_dict = build_mapping_dict(feature_mapping_df)

    return {
        "model": model,
        "calibrator": calibrator,
        "imputer": imputer,
        "model_columns": columns["model_columns"],
        "mapping_dict": mapping_dict,
        "indicator_columns": columns["indicator_columns"],
        "feature_columns": columns["feature_columns"],
        "metrics": metrics,
    }


if __name__ == "__main__":  # pragma: no cover
    main()
