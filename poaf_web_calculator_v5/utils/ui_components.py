from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


FEATURE_METADATA: dict[str, dict[str, Any]] = {
    "Age": {
        "label": "Age",
        "unit": "years",
        "group": "Demographics",
        "min": 18.0,
        "max": 100.0,
        "step": 1.0,
        "help": "Age at valve surgery.",
    },
    "COPD": {
        "label": "COPD",
        "unit": "No / Yes",
        "group": "Comorbidities",
        "help": "History of chronic obstructive pulmonary disease.",
    },
    "Acute_Heart_Failure": {
        "label": "Acute heart failure",
        "unit": "No / Yes",
        "group": "Cardiac status",
        "help": "Preoperative acute heart failure status.",
    },
    "CPB_Time_min": {
        "label": "Cardiopulmonary bypass time",
        "unit": "min",
        "group": "Operative variables",
        "min": 0.0,
        "max": 400.0,
        "step": 1.0,
        "help": "Duration of cardiopulmonary bypass.",
    },
    "Intraoperative_Transfusion": {
        "label": "Intraoperative transfusion",
        "unit": "No / Yes",
        "group": "Operative variables",
        "help": "Any intraoperative blood product transfusion.",
    },
    "MVR": {
        "label": "Mitral valve replacement (MVR)",
        "unit": "No / Yes",
        "group": "Operative variables",
        "help": "Whether mitral valve replacement was performed.",
    },
    "GFR": {
        "label": "GFR",
        "unit": "mL/min/1.73 m^2",
        "group": "Laboratory and echocardiographic variables",
        "min": 0.0,
        "max": 180.0,
        "step": 1.0,
        "help": "Estimated glomerular filtration rate.",
    },
    "SII": {
        "label": "SII",
        "unit": "index",
        "group": "Laboratory and echocardiographic variables",
        "min": 0.0,
        "max": 10000.0,
        "step": 10.0,
        "help": "Systemic immune-inflammation index.",
    },
    "LAD": {
        "label": "Left atrial diameter",
        "unit": "mm",
        "group": "Laboratory and echocardiographic variables",
        "min": 15.0,
        "max": 90.0,
        "step": 0.5,
        "help": "Preoperative left atrial diameter.",
    },
    "PT_Activity_Percent": {
        "label": "Prothrombin activity",
        "unit": "%",
        "group": "Laboratory and echocardiographic variables",
        "min": 0.0,
        "max": 160.0,
        "step": 1.0,
        "help": "Preoperative prothrombin activity percentage.",
    },
}


GROUP_ORDER = [
    "Demographics",
    "Comorbidities",
    "Cardiac status",
    "Operative variables",
    "Laboratory and echocardiographic variables",
]


def inject_css(css_path: Path) -> None:
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def feature_label(feature: str) -> str:
    return FEATURE_METADATA.get(feature, {}).get("label", feature.replace("_", " "))


def format_percent(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_metric_card(title: str, value: str, subtitle: str = "", color: str = "#2563eb") -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top-color:{color};">
            <div class="metric-title">{title}</div>
            <div class="metric-value" style="color:{color};">{value}</div>
            <div class="metric-subtitle">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_risk_badge(label: str, color: str) -> None:
    st.markdown(
        f"""
        <div class="risk-badge" style="background:{color};">
            {label}
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_information_table(features: list[str]) -> pd.DataFrame:
    rows = []
    for feature in features:
        meta = FEATURE_METADATA.get(feature, {})
        rows.append(
            {
                "Model feature": feature,
                "Display label": meta.get("label", feature),
                "Unit / coding": meta.get("unit", ""),
                "Clinical meaning": meta.get("help", ""),
            }
        )
    return pd.DataFrame(rows)
