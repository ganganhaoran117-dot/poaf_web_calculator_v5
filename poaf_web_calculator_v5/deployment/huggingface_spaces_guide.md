# Hugging Face Spaces Deployment

1. Create a new Space at Hugging Face.
2. Choose **Streamlit** as the SDK.
3. Upload the complete `poaf_web_calculator` contents.
4. Make sure `models/best_model.pkl` is present.
5. Hugging Face will install `requirements.txt` and start Streamlit automatically.
6. The public link is available from the Space page after the build succeeds.

If the model artifact is large, upload it directly through the Hugging Face web interface or use Git LFS.
