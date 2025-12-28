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
CSV_PATH = Path(r"C:\Users\acer\OneDrive\Desktop\project final\fake_news_dataset (1).csv")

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
           st.error("No trained TF-IDF or models found. Please train models first (use the Retrain button).")
      else:
           x = clean_text(news_choice)
           x_vect = tfidf.transform([x])
           model = available_models[model_choice]
           # If model supports predict_proba, show probability
           if hasattr(model, "predict_proba"):
           prob = model.predict_proba(x_vect)[0]
           # for binary, show class 0/1 mapping — we assume labels saved during training were numeric
           st.write("Prediction:", pred)
       else:
            pred = model.predict(x_vect)[0]
            st.write("Prediction:", pred)

