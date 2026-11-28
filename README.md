# Mobile App Early Warning & Competitor Intelligence

A Streamlit app that searches Google Play live, compares a primary app against 2–4 competitors,
trains classifiers to detect critical complaints, and generates an executive report with Gemini 2.5 Flash.

## Features
- Live Google Play search (`google-play-scraper`) with language and country selection
- Automated review scraping, text cleaning, and feature engineering
  (text length, exclamation count, likes, critical keyword count, posting hour)
- Target: `is_critical = 1` when rating ≤ 2 stars
- Model benchmarking: Logistic Regression vs Random Forest (`random_state=42`),
  with Accuracy, Precision, Recall, and confusion matrices; the highest-Recall model is used for prediction
- Feature influence charts and complaint-theme analysis per app
- Competitor dashboard and live complaint-risk form with suggested actions
- Gemini executive report, downloadable as TXT; cleaned data downloadable as CSV

## Run locally
```bash
pip install -r requirements.txt
python -m streamlit run app.py
```

## Gemini API key
Never commit the key to the repository.

- Locally: set the `GEMINI_API_KEY` environment variable, or paste it in the app.
- Streamlit Community Cloud: App settings → Secrets, then add:
  ```toml
  GEMINI_API_KEY = "your-key-here"
  ```

## Deploy on Streamlit Community Cloud
1. Push `app.py`, `requirements.txt`, and `README.md` to a GitHub repository.
2. Create a new app on Streamlit Community Cloud pointing to `app.py`.
3. Add `GEMINI_API_KEY` in Secrets.

## Repository structure
```
├── app.py
├── requirements.txt
└── README.md
```

## Limitations
- "Critical" is defined only by rating ≤ 2 stars, not by manually verified technical incidents.
- Theme detection uses keyword matching and is an indicator, not proof.
- Results depend on the language, country, review count, and Google Play availability.
- Features are simple numeric signals, so model performance is modest by design.