from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from .prediction import extract_positive_score


TREE_CLASS_NAMES = {
    "XGBClassifier",
    "LGBMClassifier",
    "CatBoostClassifier",
    "RandomForestClassifier",
    "ExtraTreesClassifier",
    "GradientBoostingClassifier",
    "DecisionTreeClassifier",
}


def _positive_class_values(values: Any) -> np.ndarray:
    if isinstance(values, list):
        return np.asarray(values[1] if len(values) > 1 else values[0])
    arr = np.asarray(values)
    if arr.ndim == 3:
        return arr[:, :, 1]
    return arr


def _positive_base_value(base_values: Any) -> float:
    arr = np.asarray(base_values)
    if arr.ndim == 0:
        return float(arr)
    if arr.ndim == 1 and arr.shape[0] == 2:
        return float(arr[1])
    return float(arr.ravel()[0])


def _is_tree_model(model: Any) -> bool:
    if type(model).__name__ in TREE_CLASS_NAMES:
        return True
    return isinstance(model, (RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier))


def _is_linear_model(model: Any) -> bool:
    return isinstance(model, LogisticRegression)


def compute_individual_shap(
    bundle: dict[str, Any],
    x_selected: pd.DataFrame,
    raw_feature_values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute SHAP values for the locked base model.

    Probability calibration is a post-processing step, so attribution is made
    to the underlying fitted algorithm, matching the modeling notebook.
    """
    model = bundle.get("base_model")
    if model is None:
        raise ValueError("SHAP is currently available for single-base-model bundles only.")

    feature_names = list(x_selected.columns)
    display_values = [
        raw_feature_values.get(name, x_selected.iloc[0][name]) if raw_feature_values else x_selected.iloc[0][name]
        for name in feature_names
    ]

    if _is_tree_model(model):
        explainer = shap.TreeExplainer(model)
        values = _positive_class_values(explainer.shap_values(x_selected))
        base_value = _positive_base_value(explainer.expected_value)
    elif _is_linear_model(model):
        background = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)
        explainer = shap.LinearExplainer(model, background)
        explanation = explainer(x_selected)
        values = _positive_class_values(explanation.values)
        base_value = _positive_base_value(explanation.base_values)
    else:
        background = pd.DataFrame(np.zeros((1, len(feature_names))), columns=feature_names)

        def positive_score(matrix: Any) -> np.ndarray:
            matrix_df = pd.DataFrame(matrix, columns=feature_names)
            raw = model.predict_proba(matrix_df) if hasattr(model, "predict_proba") else model.decision_function(matrix_df)
            return extract_positive_score(raw)

        explainer = shap.Explainer(positive_score, background)
        explanation = explainer(x_selected)
        values = _positive_class_values(explanation.values)
        base_value = _positive_base_value(explanation.base_values)

    values_1d = np.asarray(values).reshape(len(x_selected), len(feature_names))[0]
    explanation = shap.Explanation(
        values=values_1d,
        base_values=base_value,
        data=np.asarray(display_values, dtype=object),
        feature_names=feature_names,
    )
    contribution_table = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "SHAP value": values_1d,
                "Absolute SHAP": np.abs(values_1d),
                "Input value": display_values,
            }
        )
        .sort_values("Absolute SHAP", ascending=False)
        .reset_index(drop=True)
    )
    return {"explanation": explanation, "table": contribution_table}


def waterfall_figure(explanation: shap.Explanation, max_display: int = 10):
    plt.close("all")
    shap.plots.waterfall(explanation, max_display=max_display, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8.2, 5.6)
    fig.tight_layout()
    return fig


def contribution_bar_figure(contribution_table: pd.DataFrame, max_display: int = 10):
    data = contribution_table.head(max_display).iloc[::-1]
    colors = ["#dc2626" if value > 0 else "#2563eb" for value in data["SHAP value"]]
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.barh(data["Feature"], data["SHAP value"], color=colors, alpha=0.88)
    ax.axvline(0, color="#0f172a", linewidth=1)
    ax.set_xlabel("SHAP value")
    ax.set_ylabel("")
    ax.set_title("Top individual contributors")
    ax.grid(axis="x", alpha=0.18)
    fig.tight_layout()
    return fig


def top_contributors(contribution_table: pd.DataFrame, n: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    positive = (
        contribution_table[contribution_table["SHAP value"] > 0]
        .sort_values("SHAP value", ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    negative = (
        contribution_table[contribution_table["SHAP value"] < 0]
        .sort_values("SHAP value", ascending=True)
        .head(n)
        .reset_index(drop=True)
    )
    return positive, negative
