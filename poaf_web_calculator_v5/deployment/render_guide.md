# Render Deployment

1. Push `poaf_web_calculator` to a GitHub repository.
2. Create a new Render Web Service.
3. Choose the repository and branch.
4. Use the following build command:

```bash
pip install -r requirements.txt
```

5. Use the following start command:

```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```

6. Deploy and copy the public Render URL after the service is live.
