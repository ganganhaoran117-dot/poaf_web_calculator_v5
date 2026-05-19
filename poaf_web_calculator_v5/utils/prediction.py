from __future__ import annotations

from collections import OrderedDict
from typing import Any

import numpy as np
import pandas as pd

from .preprocessing import selected_features, transform_patient


def choose_model_score_method(estimator: Any) -> str:
    if hasattr(estimator, "predict_proba"):
        return "predict_proba"
    if hasattr(estimator, "decision_function"):
        return "decision_function"
    raise ValueError(f"{type(estimator).__name__} does not expose predict_proba or decision_function.")


def extract_positive_score(prediction_output: Any) -> np.ndarray:
    arr = np.asarray(prediction_output)
    if arr.ndim == 2:
        if arr.shape[1] == 1:
            return arr[:, 0]
        return arr[:, 1]
    return arr


def model_score(estimator: Any, x_selected: pd.DataFrame) -> np.ndarray:
    method = choose_model_score_method(estimator)
    raw = getattr(estimator, method)(x_selected)
    return extract_positive_score(raw)


def calibrated_single_model_probability(bundle: dict[str, Any], x_selected: pd.DataFrame) -> tuple[float, float]:
    model_name = bundle.get("best_model_name", "Model")
    score = model_score(bundle["base_model"], x_selected)
    calibrator = bundle.get("probability_calibrator")
    if calibrator is None:
        return float(score[0]), float(score[0])

    score_df = pd.DataFrame({model_name: score}, index=x_selected.index)
    probability = calibrator.predict_proba(score_df)[:, 1]
    return float(probability[0]), float(score[0])


def calibrated_stacking_probability(bundle: dict[str, Any], x_selected: pd.DataFrame) -> tuple[float, dict[str, float]]:
    base_models = bundle.get("base_models", {})
    base_calibrators = bundle.get("base_probability_calibrators", {})
    base_learners = list(bundle.get("stacking_base_learners", base_models.keys()))
    meta_learner = bundle.get("stacking_meta_learner")
    if not base_models or meta_learner is None:
        raise ValueError("Stacking bundle is missing base models or stacking_meta_learner.")

    calibrated_scores = OrderedDict()
    raw_scores: dict[str, float] = {}
    for name in base_learners:
        raw_score = model_score(base_models[name], x_selected)
        raw_scores[name] = float(raw_score[0])
        calibrator = base_calibrators.get(name)
        if calibrator is None:
            calibrated_scores[name] = raw_score
        else:
            score_df = pd.DataFrame({name: raw_score}, index=x_selected.index)
            calibrated_scores[name] = calibrator.predict_proba(score_df)[:, 1]

    meta_input = pd.DataFrame(calibrated_scores, index=x_selected.index)
    probability = meta_learner.predict_proba(meta_input)[:, 1]
    return float(probability[0]), raw_scores


def risk_category(probability: float, final_threshold: float | None = None) -> dict[str, str | float]:
    low_cutoff = 0.10
    high_cutoff = final_threshold if final_threshold and final_threshold > low_cutoff else 0.30

    if probability < low_cutoff:
        return {
            "label": "Low risk",
            "key": "low",
            "color": "#16a34a",
            "interpretation": "Predicted risk is below 10%. Continue routine postoperative rhythm monitoring.",
            "low_cutoff": low_cutoff,
            "high_cutoff": high_cutoff,
        }
    if probability < high_cutoff:
        return {
            "label": "Intermediate risk",
            "key": "intermediate",
            "color": "#f59e0b",
            "interpretation": "Predicted risk is above the low-risk range but below the model-derived high-risk threshold.",
            "low_cutoff": low_cutoff,
            "high_cutoff": high_cutoff,
        }
    return {
        "label": "High risk",
        "key": "high",
        "color": "#dc2626",
        "interpretation": "Predicted risk crosses the model-derived threshold. Consider closer rhythm surveillance within the research protocol.",
        "low_cutoff": low_cutoff,
        "high_cutoff": high_cutoff,
    }


def predict_patient(patient_inputs: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    raw_df, encoded_df, scaled_df, selected_df = transform_patient(patient_inputs, bundle)
    model_type = bundle.get("model_type", "single_base_learner")

    if model_type == "stacking":
        probability, raw_score = calibrated_stacking_probability(bundle, selected_df)
    else:
        probability, raw_score = calibrated_single_model_probability(bundle, selected_df)

    threshold = float(bundle.get("final_threshold", 0.30))
    category = risk_category(probability, threshold)

    return {
        "probability": probability,
        "raw_score": raw_score,
        "threshold": threshold,
        "category": category,
        "selected_features": selected_features(bundle),
        "raw_df": raw_df,
        "encoded_df": encoded_df,
        "scaled_df": scaled_df,
        "selected_scaled_df": selected_df,
    }
