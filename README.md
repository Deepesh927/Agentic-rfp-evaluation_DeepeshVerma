# Agentic RFP Evaluation

Streamlit application for AI-assisted supplier RFP evaluation and deterministic ranking.

## Streamlit Cloud setup

1. Deploy `app.py` from this GitHub repository.
2. In Streamlit Community Cloud, open **App settings > Secrets**.
3. Add:

```toml
GEMINI_API_KEY = "your_gemini_api_key"
```

4. Deploy/reboot the app.

## Local run

```bash
pip install -r requirements.txt
streamlit run app.py
```

> SQLite is used for the project demo. Streamlit Community Cloud local filesystem storage is not intended as permanent production persistence.
