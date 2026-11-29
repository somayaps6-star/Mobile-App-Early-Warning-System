import osimport os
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
GEMINI_MODEL = "gemini-3.8-flash"  # change here if Google renames the model again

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
        response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
        return response.text or "Gemini returned an empty report."
    except Exception as e:
        return f"Gemini report generation failed: {e}"


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📱 Mobile App Early Warning System")
st.caption("Live Google Play reviews • ML benchmarking • Competitor intelligence • Gemini executive report")

# ----------------------------------------------------------------------------
# Sidebar: search
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Project controls")
    st.write("Search for apps on Google Play, then select one primary app and 2–4 competitors.")
    lang_label = st.selectbox("Review language", list(LANGUAGES.keys()), index=0)
    country_label = st.selectbox("Store country", list(COUNTRIES.keys()), index=0)
    lang, country = LANGUAGES[lang_label], COUNTRIES[country_label]
    query = st.text_input("Search Google Play", placeholder="e.g. Talabat, Careem, banking app")
    max_results = st.slider("Search results", 5, 30, 15)
    if st.button("Search apps", type="primary", width="stretch"):
        if query.strip():
            try:
                st.session_state["search_results"] = run_search(query.strip(), max_results, lang, country)
                st.session_state["search_query"] = query.strip()
            except Exception as e:
                st.error(f"Google Play search failed: {e}")
        else:
            st.warning("Enter an app name first.")

# ----------------------------------------------------------------------------
# App selection and fetching
# ----------------------------------------------------------------------------
search_results = st.session_state.get("search_results", [])
if search_results:
    st.subheader(f"Search results for: {st.session_state.get('search_query', '')}")
    choices = {}
    for item in search_results:
        title = item.get("title", "Unknown app")
        app_id = item.get("appId")
        if app_id:
            choices[f"{title}  ·  {app_id}"] = app_id
    labels = list(choices.keys())

    selected_labels = st.multiselect(
        "Select 3 to 5 apps (primary + 2–4 competitors)",
        labels, max_selections=5,
        help="Choose your own app and its competitors. You will pick the primary app below."
    )
    primary_label = st.selectbox(
        "Primary app (your company's app)",
        selected_labels if selected_labels else ["— select apps first —"],
        disabled=not selected_labels,
    )
    review_limit = st.slider("Reviews to fetch per app", 50, 1000, 200, step=50)

    if st.button("Fetch reviews and run analysis", type="primary", disabled=len(selected_labels) < 3):
        # Put the primary app first
        ordered = [primary_label] + [x for x in selected_labels if x != primary_label]
        selected_ids = [choices[x] for x in ordered]
        selected_names = [x.split("  ·  ")[0] for x in ordered]
        all_rows = []
        progress = st.progress(0)
        status = st.empty()
        for i, (app_id, app_name) in enumerate(zip(selected_ids, selected_names)):
            status.write(f"Fetching reviews for {app_name}…")
            try:
                batch = fetch_reviews(app_id, review_limit, lang, country)
                if not batch:
                    st.warning(f"No reviews returned for {app_name}.")
                for r in batch:
                    all_rows.append({
                        "app_name": app_name,
                        "app_id": app_id,
                        "review": r.get("content") or "",
                        "score": r.get("score"),
                        "thumbs_up_count": r.get("thumbsUpCount", 0),
                        "at": r.get("at"),
                        "review_id": r.get("reviewId"),
                    })
            except Exception as e:
                st.warning(f"Could not fetch {app_name}: {e}")
            progress.progress((i + 1) / len(selected_ids))
        status.empty()
        progress.empty()
        if all_rows:
            st.session_state["raw_reviews"] = pd.DataFrame(all_rows)
            st.session_state["app_names"] = selected_names
            st.session_state["primary_app"] = selected_names[0]
            st.session_state.pop("executive_report", None)
            st.success(f"Collected {len(all_rows):,} raw reviews.")
        else:
            st.error("No reviews were returned. Try different apps, language/country, or a smaller review count.")

# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
if "raw_reviews" in st.session_state:
    raw = st.session_state["raw_reviews"]
    data = engineer_features(raw)
    primary = st.session_state.get("primary_app", raw["app_name"].iloc[0])

    st.divider()
    st.header("1. Data quality and collected reviews")
    if data.empty:
        st.error("After cleaning, no reviews with text remain. Try other apps or another language/country.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw reviews", f"{len(raw):,}")
    c2.metric("Usable reviews (with text)", f"{len(data):,}")
    c3.metric("Apps analyzed", data["app_name"].nunique())
    c4.metric("Critical reviews", f"{data['is_critical'].mean():.1%}")
    st.caption("Critical label: is_critical = 1 when rating ≤ 2 stars. "
               f"{len(raw) - len(data):,} empty / duplicate reviews were removed during cleaning.")

    per_app = data.groupby("app_name").size()
    missing_apps = [a for a in st.session_state.get("app_names", []) if a not in per_app.index]
    for a in missing_apps:
        st.warning(f"{a}: no usable text reviews were collected. It is excluded from the comparison.")
    for a, n in per_app.items():
        if n < MIN_REVIEWS_PER_APP:
            st.warning(f"{a}: only {n} usable reviews. Its statistics may be unreliable.")

    with st.expander("Preview cleaned data"):
        st.dataframe(data[["app_name", "review", "score", *FEATURES, "is_critical"]].head(100),
                     width="stretch")
    st.download_button("Download cleaned data (CSV)", data.to_csv(index=False).encode("utf-8-sig"),
                       "cleaned_reviews.csv", "text/csv")

    # ---------------- Model benchmarking ----------------
    st.header("2. Dynamic model benchmarking")
    fitted, scores, matrices, winner, importance = {}, pd.DataFrame(), {}, None, pd.DataFrame()
    try:
        fitted, scores, matrices, winner, importance, n_train, n_test = build_models(data)
        st.caption(f"Train size: {n_train:,} • Test size: {n_test:,} • random_state=42 • stratified split")
        st.dataframe(scores.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}"}),
                     width="stretch", hide_index=True)
        st.success(f"Selected model: {winner} — highest test-set Recall. "
                   "Recall is prioritised because missing a real critical complaint is costlier than a false alarm.")
        cols = st.columns(2)
        for col, (name, cm) in zip(cols, matrices.items()):
            with col:
                st.write(f"**{name} — Confusion Matrix**")
                st.dataframe(pd.DataFrame(cm, index=["Actual non-critical", "Actual critical"],
                                          columns=["Predicted non-critical", "Predicted critical"]))

        st.subheader("Feature influence")
        f1, f2 = st.columns(2)
        with f1:
            fig = px.bar(importance.sort_values("Random Forest importance"),
                         x="Random Forest importance", y="Feature", orientation="h",
                         title="Random Forest feature importance")
            st.plotly_chart(fig, width="stretch")
        with f2:
            fig = px.bar(importance.sort_values("Abs coefficient"),
                         x="Logistic coefficient (scaled)", y="Feature", orientation="h",
                         title="Logistic Regression coefficients (standardised)")
            st.plotly_chart(fig, width="stretch")
        st.caption("Positive logistic coefficients push a review toward 'critical'. Importance describes "
                   "correlation in this sample, not causation.")
    except Exception as e:
        st.warning(str(e))

    # ---------------- Competitor dashboard ----------------
    st.header("3. Competitor dashboard")
    agg = data.groupby("app_name", as_index=False).agg(
        review_count=("score", "size"),
        average_rating=("score", "mean"),
        critical_rate=("is_critical", "mean"),
    )
    st.dataframe(agg.style.format({"average_rating": "{:.2f}", "critical_rate": "{:.1%}"}),
                 width="stretch", hide_index=True)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(px.bar(agg, x="app_name", y="average_rating",
                               title="Average Google Play rating", range_y=[0, 5]),
                        width="stretch")
    with g2:
        st.plotly_chart(px.bar(agg, x="app_name", y="critical_rate",
                               title="Share of critical reviews",
                               labels={"critical_rate": "Critical share"}),
                        width="stretch")

    primary_row = agg[agg.app_name == primary]
    if not primary_row.empty:
        st.subheader(f"Primary app: {primary}")
        a, b, c = st.columns(3)
        a.metric("Average rating", f"{primary_row.iloc[0]['average_rating']:.2f}/5")
        b.metric("Critical complaint share", f"{primary_row.iloc[0]['critical_rate']:.1%}")
        c.metric("Review count", f"{int(primary_row.iloc[0]['review_count']):,}")

    # ---------------- Issue analysis ----------------
    st.subheader("Complaint themes per app (critical reviews only)")
    crit = data[data["is_critical"] == 1].copy()
    theme_table = pd.DataFrame()
    if crit.empty:
        st.info("No critical reviews were found in this dataset.")
    else:
        crit["categories"] = crit["review"].map(detect_categories)
        rows = []
        for app_name, grp in crit.groupby("app_name"):
            row = {"app_name": app_name, "critical_reviews": len(grp)}
            for cat in ISSUE_CATEGORIES:
                row[cat] = sum(cat in cats for cats in grp["categories"])
            rows.append(row)
        theme_table = pd.DataFrame(rows)
        st.dataframe(theme_table, width="stretch", hide_index=True)
        long = theme_table.melt(id_vars=["app_name", "critical_reviews"],
                                var_name="Theme", value_name="Mentions")
        st.plotly_chart(px.bar(long, x="app_name", y="Mentions", color="Theme", barmode="group",
                               title="Complaint themes mentioned in critical reviews"),
                        width="stretch")

        st.subheader("Recommended actions for the primary app")
        prim_crit = crit[crit["app_name"] == primary]
        shown = False
        if not prim_crit.empty:
            for cat, info in ISSUE_CATEGORIES.items():
                n = sum(cat in cats for cats in prim_crit["categories"])
                if n > 0:
                    share = n / len(prim_crit)
                    st.markdown(f"- **{cat}** — mentioned in {n} critical reviews ({share:.0%}). {info['action']}")
                    shown = True
        if not shown:
            st.info("No specific issue themes were detected in the primary app's critical reviews.")
        st.caption("Themes come from keyword matching and are indicators only. Read the underlying reviews before acting.")

    # ---------------- Live prediction ----------------
    st.header("4. Live complaint risk test")
    if winner and fitted:
        with st.form("prediction_form"):
            new_review = st.text_area("Enter a new customer review",
                                      placeholder="The app crashes whenever I try to pay…")
            likes = st.number_input("Likes / thumbs-up count", min_value=0, value=0, step=1)
            posted_hour = st.slider("Hour posted (0–23)", 0, 23, datetime.now().hour)
            submitted = st.form_submit_button("Predict complaint risk")
        if submitted:
            cleaned = clean_text(new_review)
            if not cleaned:
                st.warning("Please enter a review text first.")
            else:
                vector = pd.DataFrame([{
                    "text_length": len(cleaned),
                    "exclamation_count": cleaned.count("!"),
                    "thumbs_up_count": likes,
                    "critical_keyword_count": count_critical(cleaned),
                    "posted_hour": posted_hour,
                }], columns=FEATURES)
                model = fitted[winner]
                probability = float(model.predict_proba(vector)[0][1])
                st.metric("Estimated critical-review probability", f"{probability:.1%}")
                cats = detect_categories(cleaned)
                if probability >= 0.70:
                    st.error("High risk: review this issue promptly and check for a reproducible defect.")
                elif probability >= 0.40:
                    st.warning("Moderate risk: monitor and investigate the reported experience.")
                else:
                    st.info("Lower model-estimated risk. Continue normal monitoring.")
                if cats and probability >= 0.40:
                    st.markdown("**Suggested follow-up:**")
                    for cat in cats:
                        st.markdown(f"- **{cat}**: {ISSUE_CATEGORIES[cat]['action']}")
                st.caption("This is a model estimate based on review patterns, not proof that a defect exists.")
    else:
        st.info("Live prediction is unavailable until the models are trained successfully.")

    # ---------------- Gemini report ----------------
    st.header("5. Gemini executive report")
    api_key = st.text_input("Gemini API key (or set GEMINI_API_KEY in Streamlit Secrets)",
                            type="password", value=get_secret("GEMINI_API_KEY"))
    if st.button("Generate executive report"):
        summary = f"Primary app: {primary}\nLanguage: {lang}, Country: {country}\n\n"
        summary += agg.to_string(index=False)
        if not scores.empty:
            summary += "\n\nModel metrics (test set):\n" + scores.to_string(index=False)
            summary += "\n\nFeature influence:\n" + importance.drop(columns=["Abs coefficient"]).to_string(index=False)
        if not theme_table.empty:
            summary += "\n\nComplaint theme mentions in critical reviews:\n" + theme_table.to_string(index=False)
        if not crit.empty:
            samples = crit.groupby("app_name").head(10)[["app_name", "review"]].copy()
            samples["review"] = samples["review"].str.slice(0, 300)
            summary += "\n\nSample critical reviews per app (first 10 each, not a ranked list):\n" + "\n".join(
                samples.astype(str).agg(" | ".join, axis=1).tolist())
        with st.spinner("Generating evidence-based report…"):
            st.session_state["executive_report"] = make_gemini_report(summary, api_key)
    if st.session_state.get("executive_report"):
        st.markdown(st.session_state["executive_report"])
        st.download_button("Download executive report (TXT)",
                           st.session_state["executive_report"].encode("utf-8"),
                           "executive_report.txt", "text/plain")
else:
    st.info("Start by searching Google Play in the sidebar. Select at least three apps "
            "(one primary and two competitors), then fetch reviews.")
    st.markdown("""
    **Workflow**
    1. Search for real Google Play apps (choose language and country first).
    2. Select 3–5 apps and choose your primary app.
    3. Fetch the latest available reviews and create the unified dataset.
    4. Compare Logistic Regression and Random Forest on a held-out test set.
    5. Use the highest-Recall model for live review-risk estimates.
    """)

st.divider()
st.caption("Data source: Google Play public review listings via google-play-scraper. "
           "Availability, language, country, and rate limits may affect results.")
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


# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("📱 Mobile App Early Warning System")
st.caption("Live Google Play reviews • ML benchmarking • Competitor intelligence • Gemini executive report")

# ----------------------------------------------------------------------------
# Sidebar: search
# ----------------------------------------------------------------------------
with st.sidebar:
    st.header("Project controls")
    st.write("Search for apps on Google Play, then select one primary app and 2–4 competitors.")
    lang_label = st.selectbox("Review language", list(LANGUAGES.keys()), index=0)
    country_label = st.selectbox("Store country", list(COUNTRIES.keys()), index=0)
    lang, country = LANGUAGES[lang_label], COUNTRIES[country_label]
    query = st.text_input("Search Google Play", placeholder="e.g. Talabat, Careem, banking app")
    max_results = st.slider("Search results", 5, 30, 15)
    if st.button("Search apps", type="primary", width="stretch"):
        if query.strip():
            try:
                st.session_state["search_results"] = run_search(query.strip(), max_results, lang, country)
                st.session_state["search_query"] = query.strip()
            except Exception as e:
                st.error(f"Google Play search failed: {e}")
        else:
            st.warning("Enter an app name first.")

# ----------------------------------------------------------------------------
# App selection and fetching
# ----------------------------------------------------------------------------
search_results = st.session_state.get("search_results", [])
if search_results:
    st.subheader(f"Search results for: {st.session_state.get('search_query', '')}")
    choices = {}
    for item in search_results:
        title = item.get("title", "Unknown app")
        app_id = item.get("appId")
        if app_id:
            choices[f"{title}  ·  {app_id}"] = app_id
    labels = list(choices.keys())

    selected_labels = st.multiselect(
        "Select 3 to 5 apps (primary + 2–4 competitors)",
        labels, max_selections=5,
        help="Choose your own app and its competitors. You will pick the primary app below."
    )
    primary_label = st.selectbox(
        "Primary app (your company's app)",
        selected_labels if selected_labels else ["— select apps first —"],
        disabled=not selected_labels,
    )
    review_limit = st.slider("Reviews to fetch per app", 50, 1000, 200, step=50)

    if st.button("Fetch reviews and run analysis", type="primary", disabled=len(selected_labels) < 3):
        # Put the primary app first
        ordered = [primary_label] + [x for x in selected_labels if x != primary_label]
        selected_ids = [choices[x] for x in ordered]
        selected_names = [x.split("  ·  ")[0] for x in ordered]
        all_rows = []
        progress = st.progress(0)
        status = st.empty()
        for i, (app_id, app_name) in enumerate(zip(selected_ids, selected_names)):
            status.write(f"Fetching reviews for {app_name}…")
            try:
                batch = fetch_reviews(app_id, review_limit, lang, country)
                if not batch:
                    st.warning(f"No reviews returned for {app_name}.")
                for r in batch:
                    all_rows.append({
                        "app_name": app_name,
                        "app_id": app_id,
                        "review": r.get("content") or "",
                        "score": r.get("score"),
                        "thumbs_up_count": r.get("thumbsUpCount", 0),
                        "at": r.get("at"),
                        "review_id": r.get("reviewId"),
                    })
            except Exception as e:
                st.warning(f"Could not fetch {app_name}: {e}")
            progress.progress((i + 1) / len(selected_ids))
        status.empty()
        progress.empty()
        if all_rows:
            st.session_state["raw_reviews"] = pd.DataFrame(all_rows)
            st.session_state["app_names"] = selected_names
            st.session_state["primary_app"] = selected_names[0]
            st.session_state.pop("executive_report", None)
            st.success(f"Collected {len(all_rows):,} raw reviews.")
        else:
            st.error("No reviews were returned. Try different apps, language/country, or a smaller review count.")

# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
if "raw_reviews" in st.session_state:
    raw = st.session_state["raw_reviews"]
    data = engineer_features(raw)
    primary = st.session_state.get("primary_app", raw["app_name"].iloc[0])

    st.divider()
    st.header("1. Data quality and collected reviews")
    if data.empty:
        st.error("After cleaning, no reviews with text remain. Try other apps or another language/country.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Raw reviews", f"{len(raw):,}")
    c2.metric("Usable reviews (with text)", f"{len(data):,}")
    c3.metric("Apps analyzed", data["app_name"].nunique())
    c4.metric("Critical reviews", f"{data['is_critical'].mean():.1%}")
    st.caption("Critical label: is_critical = 1 when rating ≤ 2 stars. "
               f"{len(raw) - len(data):,} empty / duplicate reviews were removed during cleaning.")

    per_app = data.groupby("app_name").size()
    missing_apps = [a for a in st.session_state.get("app_names", []) if a not in per_app.index]
    for a in missing_apps:
        st.warning(f"{a}: no usable text reviews were collected. It is excluded from the comparison.")
    for a, n in per_app.items():
        if n < MIN_REVIEWS_PER_APP:
            st.warning(f"{a}: only {n} usable reviews. Its statistics may be unreliable.")

    with st.expander("Preview cleaned data"):
        st.dataframe(data[["app_name", "review", "score", *FEATURES, "is_critical"]].head(100),
                     width="stretch")
    st.download_button("Download cleaned data (CSV)", data.to_csv(index=False).encode("utf-8-sig"),
                       "cleaned_reviews.csv", "text/csv")

    # ---------------- Model benchmarking ----------------
    st.header("2. Dynamic model benchmarking")
    fitted, scores, matrices, winner, importance = {}, pd.DataFrame(), {}, None, pd.DataFrame()
    try:
        fitted, scores, matrices, winner, importance, n_train, n_test = build_models(data)
        st.caption(f"Train size: {n_train:,} • Test size: {n_test:,} • random_state=42 • stratified split")
        st.dataframe(scores.style.format({"Accuracy": "{:.3f}", "Precision": "{:.3f}", "Recall": "{:.3f}"}),
                     width="stretch", hide_index=True)
        st.success(f"Selected model: {winner} — highest test-set Recall. "
                   "Recall is prioritised because missing a real critical complaint is costlier than a false alarm.")
        cols = st.columns(2)
        for col, (name, cm) in zip(cols, matrices.items()):
            with col:
                st.write(f"**{name} — Confusion Matrix**")
                st.dataframe(pd.DataFrame(cm, index=["Actual non-critical", "Actual critical"],
                                          columns=["Predicted non-critical", "Predicted critical"]))

        st.subheader("Feature influence")
        f1, f2 = st.columns(2)
        with f1:
            fig = px.bar(importance.sort_values("Random Forest importance"),
                         x="Random Forest importance", y="Feature", orientation="h",
                         title="Random Forest feature importance")
            st.plotly_chart(fig, width="stretch")
        with f2:
            fig = px.bar(importance.sort_values("Abs coefficient"),
                         x="Logistic coefficient (scaled)", y="Feature", orientation="h",
                         title="Logistic Regression coefficients (standardised)")
            st.plotly_chart(fig, width="stretch")
        st.caption("Positive logistic coefficients push a review toward 'critical'. Importance describes "
                   "correlation in this sample, not causation.")
    except Exception as e:
        st.warning(str(e))

    # ---------------- Competitor dashboard ----------------
    st.header("3. Competitor dashboard")
    agg = data.groupby("app_name", as_index=False).agg(
        review_count=("score", "size"),
        average_rating=("score", "mean"),
        critical_rate=("is_critical", "mean"),
    )
    st.dataframe(agg.style.format({"average_rating": "{:.2f}", "critical_rate": "{:.1%}"}),
                 width="stretch", hide_index=True)
    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(px.bar(agg, x="app_name", y="average_rating",
                               title="Average Google Play rating", range_y=[0, 5]),
                        width="stretch")
    with g2:
        st.plotly_chart(px.bar(agg, x="app_name", y="critical_rate",
                               title="Share of critical reviews",
                               labels={"critical_rate": "Critical share"}),
                        width="stretch")

    primary_row = agg[agg.app_name == primary]
    if not primary_row.empty:
        st.subheader(f"Primary app: {primary}")
        a, b, c = st.columns(3)
        a.metric("Average rating", f"{primary_row.iloc[0]['average_rating']:.2f}/5")
        b.metric("Critical complaint share", f"{primary_row.iloc[0]['critical_rate']:.1%}")
        c.metric("Review count", f"{int(primary_row.iloc[0]['review_count']):,}")

    # ---------------- Issue analysis ----------------
    st.subheader("Complaint themes per app (critical reviews only)")
    crit = data[data["is_critical"] == 1].copy()
    theme_table = pd.DataFrame()
    if crit.empty:
        st.info("No critical reviews were found in this dataset.")
    else:
        crit["categories"] = crit["review"].map(detect_categories)
        rows = []
        for app_name, grp in crit.groupby("app_name"):
            row = {"app_name": app_name, "critical_reviews": len(grp)}
            for cat in ISSUE_CATEGORIES:
                row[cat] = sum(cat in cats for cats in grp["categories"])
            rows.append(row)
        theme_table = pd.DataFrame(rows)
        st.dataframe(theme_table, width="stretch", hide_index=True)
        long = theme_table.melt(id_vars=["app_name", "critical_reviews"],
                                var_name="Theme", value_name="Mentions")
        st.plotly_chart(px.bar(long, x="app_name", y="Mentions", color="Theme", barmode="group",
                               title="Complaint themes mentioned in critical reviews"),
                        width="stretch")

        st.subheader("Recommended actions for the primary app")
        prim_crit = crit[crit["app_name"] == primary]
        shown = False
        if not prim_crit.empty:
            for cat, info in ISSUE_CATEGORIES.items():
                n = sum(cat in cats for cats in prim_crit["categories"])
                if n > 0:
                    share = n / len(prim_crit)
                    st.markdown(f"- **{cat}** — mentioned in {n} critical reviews ({share:.0%}). {info['action']}")
                    shown = True
        if not shown:
            st.info("No specific issue themes were detected in the primary app's critical reviews.")
        st.caption("Themes come from keyword matching and are indicators only. Read the underlying reviews before acting.")

    # ---------------- Live prediction ----------------
    st.header("4. Live complaint risk test")
    if winner and fitted:
        with st.form("prediction_form"):
            new_review = st.text_area("Enter a new customer review",
                                      placeholder="The app crashes whenever I try to pay…")
            likes = st.number_input("Likes / thumbs-up count", min_value=0, value=0, step=1)
            posted_hour = st.slider("Hour posted (0–23)", 0, 23, datetime.now().hour)
            submitted = st.form_submit_button("Predict complaint risk")
        if submitted:
            cleaned = clean_text(new_review)
            if not cleaned:
                st.warning("Please enter a review text first.")
            else:
                vector = pd.DataFrame([{
                    "text_length": len(cleaned),
                    "exclamation_count": cleaned.count("!"),
                    "thumbs_up_count": likes,
                    "critical_keyword_count": count_critical(cleaned),
                    "posted_hour": posted_hour,
                }], columns=FEATURES)
                model = fitted[winner]
                probability = float(model.predict_proba(vector)[0][1])
                st.metric("Estimated critical-review probability", f"{probability:.1%}")
                cats = detect_categories(cleaned)
                if probability >= 0.70:
                    st.error("High risk: review this issue promptly and check for a reproducible defect.")
                elif probability >= 0.40:
                    st.warning("Moderate risk: monitor and investigate the reported experience.")
                else:
                    st.info("Lower model-estimated risk. Continue normal monitoring.")
                if cats and probability >= 0.40:
                    st.markdown("**Suggested follow-up:**")
                    for cat in cats:
                        st.markdown(f"- **{cat}**: {ISSUE_CATEGORIES[cat]['action']}")
                st.caption("This is a model estimate based on review patterns, not proof that a defect exists.")
    else:
        st.info("Live prediction is unavailable until the models are trained successfully.")

    # ---------------- Gemini report ----------------
    st.header("5. Gemini 2.5 Flash executive report")
    api_key = st.text_input("Gemini API key (or set GEMINI_API_KEY in Streamlit Secrets)",
                            type="password", value=get_secret("GEMINI_API_KEY"))
    if st.button("Generate executive report"):
        summary = f"Primary app: {primary}\nLanguage: {lang}, Country: {country}\n\n"
        summary += agg.to_string(index=False)
        if not scores.empty:
            summary += "\n\nModel metrics (test set):\n" + scores.to_string(index=False)
            summary += "\n\nFeature influence:\n" + importance.drop(columns=["Abs coefficient"]).to_string(index=False)
        if not theme_table.empty:
            summary += "\n\nComplaint theme mentions in critical reviews:\n" + theme_table.to_string(index=False)
        if not crit.empty:
            samples = crit.groupby("app_name").head(10)[["app_name", "review"]].copy()
            samples["review"] = samples["review"].str.slice(0, 300)
            summary += "\n\nSample critical reviews per app (first 10 each, not a ranked list):\n" + "\n".join(
                samples.astype(str).agg(" | ".join, axis=1).tolist())
        with st.spinner("Generating evidence-based report…"):
            st.session_state["executive_report"] = make_gemini_report(summary, api_key)
    if st.session_state.get("executive_report"):
        st.markdown(st.session_state["executive_report"])
        st.download_button("Download executive report (TXT)",
                           st.session_state["executive_report"].encode("utf-8"),
                           "executive_report.txt", "text/plain")   
else:
    st.info("Start by searching Google Play in the sidebar. Select at least three apps "
            "(one primary and two competitors), then fetch reviews.")
    st.markdown("""
    **Workflow**
    1. Search for real Google Play apps (choose language and country first).
    2. Select 3–5 apps and choose your primary app.
    3. Fetch the latest available reviews and create the unified dataset.
    4. Compare Logistic Regression and Random Forest on a held-out test set.
    5. Use the highest-Recall model for live review-risk estimates.
    """)

st.divider()
st.caption("Data source: Google Play public review listings via google-play-scraper. "
           "Availability, language, country, and rate limits may affect results.")
