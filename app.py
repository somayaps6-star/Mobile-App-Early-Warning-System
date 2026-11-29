import os
import re
import html
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from google_play_scraper import search, reviews, Sort
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Mobile App Early Warning & Competitor Intelligence",
                   page_icon="📱", layout="wide")

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
CRITICAL_TERMS = [
    "crash", "crashes", "crashing", "freeze", "frozen", "bug", "error",
    "not working", "doesn't work", "does not work", "failed", "failure",
    "login", "payment", "transaction", "security", "hack", "stuck",
    "تعطل", "يتعطل", "لا يعمل", "مشكلة", "خطأ", "دفع", "تسجيل الدخول",
    "تجمّد", "تجمد", "اختراق", "يعلق", "يفصل", "ما يشتغل", "لا يفتح"
]

FEATURES = ["text_length", "exclamation_count", "thumbs_up_count",
            "critical_keyword_count", "posted_hour"]

# Issue categories used for competitor weakness analysis and recommendations
ISSUE_CATEGORIES = {
    "Crashes / Freezes": {
        "terms": ["crash", "freeze", "frozen", "stuck", "تعطل", "يتعطل", "تجمد", "تجمّد", "يعلق", "لا يفتح"],
        "action": "Review crash logs (Crashlytics / Play Console vitals), prioritise the most affected devices and OS versions, and ship a stability hotfix."
    },
    "Login / Account": {
        "terms": ["login", "log in", "sign in", "password", "otp", "تسجيل الدخول", "كلمة المرور"],
        "action": "Audit the authentication flow (OTP delivery, session expiry, password reset) and monitor login failure rate."
    },
    "Payment / Transactions": {
        "terms": ["payment", "transaction", "charged", "refund", "card", "دفع", "الدفع", "تحويل", "استرداد"],
        "action": "Check the payment gateway success rate and error codes, and add clearer failure messages and a refund status screen."
    },
    "Bugs / Errors": {
        "terms": ["bug", "error", "not working", "doesn't work", "does not work", "failed", "failure",
                  "لا يعمل", "خطأ", "مشكلة", "ما يشتغل", "يفصل"],
        "action": "Triage reproducible defects from these reviews into the backlog and add regression tests for the affected flows."
    },
    "Security": {
        "terms": ["security", "hack", "hacked", "scam", "fraud", "اختراق", "احتيال", "نصب"],
        "action": "Escalate to the security team immediately and verify account-takeover and fraud reports."
    },
}

LANGUAGES = {
    "English (en)": "en",
    "Arabic (ar)": "ar",
}
COUNTRIES = {
    "United States (us)": "us",
    "Saudi Arabia (sa)": "sa",
    "United Arab Emirates (ae)": "ae",
    "Egypt (eg)": "eg",
    "Jordan (jo)": "jo",
    "Kuwait (kw)": "kw",
    "United Kingdom (gb)": "gb",
}

MIN_REVIEWS_PER_APP = 30


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def get_secret(name: str) -> str:
    """Read from Streamlit Secrets, then environment, without crashing if no secrets file."""
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, "")


def clean_text(value) -> str:
    value = html.unescape(str(value or ""))
    value = re.sub(r"<[^>]+>", " ", value)
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def count_critical(text: str) -> int:
    t = str(text).lower()
    return sum(t.count(term.lower()) for term in CRITICAL_TERMS)


def detect_categories(text: str) -> list:
    t = str(text).lower()
    return [name for name, info in ISSUE_CATEGORIES.items()
            if any(term.lower() in t for term in info["terms"])]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["review"] = out["review"].fillna("").map(clean_text)
    # Remove empty reviews (star-only ratings) and duplicates
    out = out[out["review"].str.len() > 0]
    if "review_id" in out.columns:
        out = out.drop_duplicates(subset=["app_id", "review_id"])
    out["text_length"] = out["review"].str.len()
    out["exclamation_count"] = out["review"].str.count("!")
    out["thumbs_up_count"] = pd.to_numeric(out["thumbs_up_count"], errors="coerce").fillna(0)
    out["critical_keyword_count"] = out["review"].map(count_critical)
    out["at"] = pd.to_datetime(out["at"], errors="coerce", utc=True)
    out["posted_hour"] = out["at"].dt.hour.fillna(0).astype(int)
    out["score"] = pd.to_numeric(out["score"], errors="coerce")
    out = out.dropna(subset=["score"])
    out["is_critical"] = (out["score"] <= 2).astype(int)
    return out.reset_index(drop=True)


@st.cache_data(show_spinner=False)
def run_search(query: str, n: int, lang: str, country: str):
    return search(query, n_hits=n, lang=lang, country=country)


@st.cache_data(show_spinner=False)
def fetch_reviews(app_id: str, count: int, lang: str, country: str):
    batch, _ = reviews(app_id, lang=lang, country=country, sort=Sort.NEWEST, count=count)
    return batch


@st.cache_resource(show_spinner="Training models…")
def build_models(data: pd.DataFrame):
    X = data[FEATURES].replace([np.inf, -np.inf], np.nan)
    y = data["is_critical"].astype(int)
    counts = y.value_counts()
    if len(counts) < 2 or counts.min() < 2 or len(data) < 8:
        raise ValueError(
            "Not enough examples from both classes to evaluate the classifiers reliably. "
            "Fetch more reviews or choose apps with a mix of ratings (both ≤2 and >2 stars)."
        )
    test_count = max(2, int(round(len(data) * 0.25)))
    if test_count >= len(data):
        test_count = len(data) - 2
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_count, random_state=42, stratify=y
    )
    models = {
        "Logistic Regression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)),
        ]),
        "Random Forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=42, min_samples_leaf=2)),
        ]),
    }
    fitted, rows, matrices = {}, [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name] = model
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
        })
        matrices[name] = confusion_matrix(y_test, pred, labels=[0, 1])
    scores = pd.DataFrame(rows).sort_values(["Recall", "Precision"], ascending=False).reset_index(drop=True)
    winner = scores.iloc[0]["Model"]

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Random Forest importance": fitted["Random Forest"].named_steps["model"].feature_importances_,
        "Logistic coefficient (scaled)": fitted["Logistic Regression"].named_steps["model"].coef_[0],
    })
    importance["Abs coefficient"] = importance["Logistic coefficient (scaled)"].abs()
    return fitted, scores, matrices, winner, importance, len(X_train), len(X_test)


def make_gemini_report(summary: str, api_key: str) -> str:
    if not api_key:
        return "Please provide a Gemini API key first."
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = f"""
You are a senior mobile product intelligence analyst. Write a concise executive report
based only on the supplied measured data. Do not invent causes or facts. Clearly distinguish
observed evidence from hypotheses. Include: executive summary, primary-app position,
competitor comparison (technical weaknesses of each competitor), customer pain points
supported by the data, limitations, and prioritized actions (immediate, next sprint, strategic).
Explain that critical complaints are operationally defined as ratings <= 2 stars,
not manually verified technical incidents.
DATA:
{summary}
"""
        response = client.models.generate_content(model="gemini-2.5-flash", contents=prompt)
        return response.text or "Gemini returned an empty report."
    except Exception as e:
        return f"Gemini report generation failed: {e}"
