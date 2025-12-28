# news_fake_app.py
import streamlit as st
import pandas as pd
import pickle
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
import random
import re
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

MODEL_DIR = Path("models")
CSV_PATH = Path("fake_news_dataset (1).csv")

def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

st.title("📰 Fake News Detection App")
st.write("Select a news article and model to detect whether it's **Fake** or **Real**.")

# load data
try:
    df = pd.read_csv(CSV_PATH)
   
except Exception as e:
    st.error(f"Could not load CSV: {e}")
    st.stop()

if "text" not in df.columns:
    st.error("CSV does not contain 'text' column.")
    st.stop()

texts = df["text"].dropna().astype(str).tolist()


# try to load tfidf and available models
tfidf_path = MODEL_DIR / "tfidf.pkl"
available_models = {}
if tfidf_path.exists():
    with open(tfidf_path, "rb") as f:
        tfidf = pickle.load(f)
    for p in MODEL_DIR.glob("*.pkl"):
        if p.name == "tfidf.pkl":
            continue
        model_name = p.stem
        try:
            with open(p, "rb") as f:
                m = pickle.load(f)
            available_models[model_name] = m
        except Exception as e:
            st.warning(f"Could not load model {model_name}: {e}")
else:
    tfidf = None

# UI: model selection
model_choice = st.selectbox("Select a Model:", ["-- none --"] + list(available_models.keys()))

# UI: select news from dropdown
news_choice = st.selectbox("🗞️ Select a news article from dataset:", texts)

# Predict button
if st.button("🔍 Predict"):
    if tfidf is None or model_choice == "-- none --":
        st.error("No trained TF-IDF or models found.")
    else:
        x = clean_text(news_choice)
        x_vect = tfidf.transform([x])
        model = available_models[model_choice]

        pred = int(model.predict(x_vect)[0])

        # ✅ Correct label mapping
        label_map = {
            0: "Real News ✅",
            1: "Fake News ❌"
        }

        st.subheader("Prediction Result")
        st.write(label_map[pred])

        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(x_vect)[0]
            st.write("Confidence:")
            st.write(f"Real: {prob[0]:.2f}")
            st.write(f"Fake: {prob[1]:.2f}")


