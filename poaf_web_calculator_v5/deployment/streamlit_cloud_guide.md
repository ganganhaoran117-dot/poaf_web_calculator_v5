# Streamlit Community Cloud Deployment

1. Create a GitHub repository for `poaf_web_calculator`.
2. Confirm these files are included:
   - `app.py`
   - `requirements.txt`
   - `packages.txt`
   - `.streamlit/config.toml`
   - `utils/`
   - `assets/`
   - `models/best_model.pkl`
3. Open Streamlit Community Cloud and create a new app.
4. Select the repository and branch.
5. Set **Main file path** to `app.py`.
6. Deploy the app.
7. Copy the deployed public URL from the app dashboard.

For large model files, enable Git LFS before pushing the repository.
