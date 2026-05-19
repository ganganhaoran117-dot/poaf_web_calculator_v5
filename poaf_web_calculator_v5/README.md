# Valve Surgery POAF Risk Calculator V5

This version matches the approved reference layout:

- Blue gradient title banner
- Left two-column patient input card aligned with the right result card
- Right prediction dashboard with large risk value, risk badge, gauge, and clinical recommendation
- SHAP section below the calculator after clicking Calculate POAF Risk

## Local Run

```bash
cd poaf_web_calculator_v5
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud

Upload the full folder and set the main file path to:

```text
poaf_web_calculator_v5/app.py
```

This calculator is intended for research use only and should not replace clinical judgement.
