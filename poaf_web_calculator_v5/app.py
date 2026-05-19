from __future__ import annotations

import warnings
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.exceptions import InconsistentVersionWarning

from utils.prediction import predict_patient
from utils.preprocessing import MODEL_FILENAME, feature_means, load_model_bundle
from utils.ui_components import FEATURE_METADATA, feature_information_table, feature_label, format_percent, inject_css


warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / MODEL_FILENAME

st.set_page_config(
    page_title="POAF Risk Calculator",
    page_icon="AF",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_model_bundle(MODEL_PATH)


CLINICAL_RECOMMENDATIONS = {
    "low": "The predicted risk of new-onset postoperative atrial fibrillation after valve surgery is low. Routine postoperative rhythm monitoring is recommended. Maintain adequate oxygenation, pain control, fluid balance, and electrolyte correction.",
    "intermediate": "The predicted risk of new-onset postoperative atrial fibrillation after valve surgery is moderate. Enhanced rhythm surveillance is recommended, especially during the early postoperative period. Clinicians should actively correct reversible triggers, including electrolyte imbalance, hypoxia, pain, infection, anemia, and volume overload.",
    "high": "The predicted risk of new-onset postoperative atrial fibrillation after valve surgery is high. Close rhythm monitoring and early preventive management are recommended. Optimize hemodynamics, oxygenation, volume status, pain control, and electrolytes, and avoid unnecessary interruption of beta-blockers when tolerated.",
}

DISPLAY_LABELS = {
    "low": "Low risk",
    "intermediate": "Moderate risk",
    "high": "High risk",
}


def default_patient_inputs(bundle: dict) -> dict[str, float]:
    means = feature_means(bundle)
    patient: dict[str, float] = {}
    for feature in bundle["selected_features"]:
        if FEATURE_METADATA.get(feature, {}).get("unit") == "No / Yes":
            patient[feature] = 0.0
        else:
            patient[feature] = float(means.get(feature, 0.0))
    return patient


def risk_gauge(probability: float, threshold: float, color: str):
    threshold_pct = threshold * 100
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "font": {"size": 42, "color": "#07101e"}},
            gauge={
                "shape": "angular",
                "axis": {
                    "range": [0, 100],
                    "tickmode": "array",
                    "tickvals": [0, 25, 50, 75, 100],
                    "ticktext": ["0", "25", "50", "75", "100"],
                    "tickfont": {"size": 12, "color": "#65758b"},
                    "tickwidth": 0,
                },
                "bar": {"color": color, "thickness": 0.18},
                "bgcolor": "rgba(0,0,0,0)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 10], "color": "#d9f7e5"},
                    {"range": [10, threshold_pct], "color": "#fff1b8"},
                    {"range": [threshold_pct, 100], "color": "#ffd8d5"},
                ],
                "threshold": {
                    "line": {"color": "#101827", "width": 4},
                    "thickness": 0.78,
                    "value": threshold_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=250,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, Arial"},
    )
    return fig


def render_feature_control(feature: str, means: dict[str, float]) -> float:
    meta = FEATURE_METADATA.get(feature, {})
    label = meta.get("label", feature.replace("_", " "))
    unit = meta.get("unit", "")
    help_text = meta.get("help", "")

    if unit == "No / Yes":
        value = st.selectbox(
            label,
            options=[0, 1],
            index=0,
            format_func=lambda item: "No" if item == 0 else "Yes",
            help=help_text,
            key=f"input_{feature}",
        )
        return float(value)

    default = float(means.get(feature, 0.0))
    min_value = float(meta.get("min", 0.0))
    max_value = float(meta.get("max", max(default * 2, 1.0)))
    default = min(max(default, min_value), max_value)
    field_label = f"{label} ({unit})" if unit else label
    return float(
        st.number_input(
            field_label,
            min_value=min_value,
            max_value=max_value,
            value=default,
            step=float(meta.get("step", 1.0)),
            help=help_text,
            key=f"input_{feature}",
        )
    )


def render_inputs(bundle: dict) -> tuple[bool, dict[str, float]]:
    means = feature_means(bundle)
    features = list(bundle["selected_features"])
    patient_inputs: dict[str, float] = {}

    st.markdown('<div class="main-card-marker patient-card-marker"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Patient variables</div>', unsafe_allow_html=True)
    with st.form("poaf_input_form", border=False):
        for idx in range(0, len(features), 2):
            cols = st.columns(2, gap="medium")
            for col, feature in zip(cols, features[idx : idx + 2]):
                with col:
                    patient_inputs[feature] = render_feature_control(feature, means)

        submitted = st.form_submit_button("Calculate POAF Risk", type="primary", use_container_width=True)
    return submitted, patient_inputs


def render_result_panel(result: dict, model_name: str) -> None:
    probability = float(result["probability"])
    threshold = float(result["threshold"])
    category = result["category"]
    key = str(category["key"])
    color = str(category["color"])
    display_label = DISPLAY_LABELS.get(key, str(category["label"]))
    recommendation = CLINICAL_RECOMMENDATIONS.get(key, "")

    st.markdown('<div class="main-card-marker result-card-marker"></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="risk-header-row">
            <div>
                <div class="section-kicker">PREDICTED POAF RISK</div>
                <div class="risk-big" style="color:{color};">{probability * 100:.2f}<span>%</span></div>
            </div>
            <div class="risk-badge" style="background:{color};">{display_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.plotly_chart(risk_gauge(probability, threshold, color), use_container_width=True, config={"displayModeBar": False})
    st.markdown(
        f"""
        <div class="interpretation-card">
            <strong>Clinical interpretation</strong>
            <p>{recommendation}</p>
            <small>Model: {model_name}. High-risk threshold: {format_percent(threshold)}.</small>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_contributor_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.caption("No contributors in this direction for the current patient.")
        return
    table = df[["Feature", "Input value", "SHAP value"]].copy()
    table["Feature"] = table["Feature"].map(feature_label)
    table["SHAP value"] = table["SHAP value"].map(lambda value: f"{value:+.4f}")
    st.dataframe(table, hide_index=True, use_container_width=True)


def render_shap_section(bundle: dict, result: dict, patient_inputs: dict[str, float]) -> None:
    from utils.shap_utils import compute_individual_shap, contribution_bar_figure, top_contributors, waterfall_figure

    st.markdown('<div id="shap-waterfall-plot" class="shap-anchor"></div>', unsafe_allow_html=True)
    st.markdown("### Individual SHAP explanation")
    st.markdown(
        """
        <div class="section-note">
            SHAP values explain the locked base model before logistic probability calibration.
        </div>
        """,
        unsafe_allow_html=True,
    )
    try:
        shap_result = compute_individual_shap(bundle, result["selected_scaled_df"], patient_inputs)
        contribution_table = shap_result["table"]
        positive, negative = top_contributors(contribution_table)

        shap_left, shap_right = st.columns([1.1, 0.9], gap="large")
        with shap_left:
            with st.container(border=True):
                st.markdown("#### SHAP waterfall plot")
                st.pyplot(waterfall_figure(shap_result["explanation"]), clear_figure=True)
        with shap_right:
            with st.container(border=True):
                st.markdown("#### Top contributing predictors")
                st.pyplot(contribution_bar_figure(contribution_table), clear_figure=True)

        pos_col, neg_col = st.columns(2, gap="large")
        with pos_col:
            with st.container(border=True):
                st.markdown("#### Top risk-increasing factors")
                render_contributor_table(positive)
        with neg_col:
            with st.container(border=True):
                st.markdown("#### Top risk-decreasing factors")
                render_contributor_table(negative)
    except Exception as exc:
        st.warning(f"Prediction was completed, but SHAP visualization failed: {exc}")


def main() -> None:
    inject_css(BASE_DIR / "assets" / "style.css")

    try:
        bundle = get_bundle()
    except Exception as exc:
        st.error("The POAF model could not be loaded.")
        st.info(str(exc))
        st.stop()

    model_name = bundle.get("best_model_name", "Model")
    selected = list(bundle["selected_features"])

    if "patient_inputs_v4" not in st.session_state:
        st.session_state["patient_inputs_v4"] = default_patient_inputs(bundle)
    if "prediction_result_v4" not in st.session_state:
        st.session_state["prediction_result_v4"] = predict_patient(st.session_state["patient_inputs_v4"], bundle)
    if "show_shap_v4" not in st.session_state:
        st.session_state["show_shap_v4"] = False

    st.markdown(
        """
        <section class="hero">
            <div class="hero-kicker">INTERPRETABLE CLINICAL MACHINE LEARNING</div>
            <h1>Valve Surgery POAF Risk Calculator</h1>
            <p>An interpretable machine learning-based prediction tool for new-onset postoperative atrial fibrillation after valve surgery.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    left_col, right_col = st.columns([0.98, 1.02], gap="medium")
    with left_col:
        with st.container(border=True):
            submitted, patient_inputs = render_inputs(bundle)
            if submitted:
                try:
                    result = predict_patient(patient_inputs, bundle)
                    st.session_state["patient_inputs_v4"] = patient_inputs
                    st.session_state["prediction_result_v4"] = result
                    st.session_state["show_shap_v4"] = True
                except Exception as exc:
                    st.error(str(exc))

    with right_col:
        with st.container(border=True):
            render_result_panel(st.session_state["prediction_result_v4"], model_name)

    if st.session_state["show_shap_v4"]:
        render_shap_section(bundle, st.session_state["prediction_result_v4"], st.session_state["patient_inputs_v4"])
    else:
        st.markdown('<div id="shap-waterfall-plot" class="shap-anchor"></div>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("### Individual SHAP explanation")
            st.caption("Click Calculate POAF Risk to generate patient-specific SHAP plots below the score panel.")

    with st.expander("Model notes, variable explanation, and disclaimer", expanded=False):
        st.markdown(
            f"""
            **Final algorithm:** `{model_name}`  
            **Selected feature count:** `{len(selected)}`  
            **Final model-derived high-risk threshold:** `{format_percent(float(bundle.get("final_threshold", 0.30)))}`

            This calculator is intended for research use only and should not replace clinical judgement.
            Do not enter identifiable patient information into public deployments.
            """
        )
        st.dataframe(feature_information_table(selected), hide_index=True, use_container_width=True)

    st.markdown(
        """
        <footer>
            Model developed for research use. Not intended as a standalone clinical decision-making tool.
        </footer>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
