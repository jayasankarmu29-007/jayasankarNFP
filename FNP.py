import streamlit as st
import pandas as pd
import pickle
import re
from pathlib import Path

# ---------------- CONFIG ----------------
MODEL_DIR = Path("models")
CSV_PATH = Path(r"C:\Users\acer\OneDrive\Desktop\project final\fake_news_dataset.csv")

# ---------------- FUNCTIONS ----------------
def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---------------- UI ----------------
st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

st.title("📰 Fake News Detection App")
st.write("Pick a news article and a model to check if it’s **Fake** or **Real**.")

# ---------------- LOAD DATA ----------------
try:
    df = pd.read_csv(CSV_PATH)
except Exception as e:
    st.error(f"❌ Could not load dataset: {e}")
    st.stop()

required_cols = {"text", "label"}
if not required_cols.issubset(df.columns):
    st.error("❌ Dataset must contain 'text' and 'label' columns.")
    st.stop()

df = df.dropna(subset=["text", "label"])
texts = df["text"].astype(str).tolist()

# ---------------- LOAD TF-IDF ----------------
tfidf_path = MODEL_DIR / "tfidf.pkl"
if not tfidf_path.exists():
    st.error("❌ tfidf.pkl not found in models folder.")
    st.stop()

with open(tfidf_path, "rb") as f:
    tfidf = pickle.load(f)

# ---------------- LOAD MODELS ----------------
available_models = {}

for pkl in MODEL_DIR.glob("*.pkl"):
    if pkl.name == "tfidf.pkl":
        continue
    try:
        with open(pkl, "rb") as f:
            model = pickle.load(f)
        available_models[pkl.stem] = model
    except Exception as e:
        st.warning(f"⚠️ Could not load {pkl.stem}: {e}")

if not available_models:
    st.error("❌ No trained models found in models folder.")
    st.stop()

# ---------------- USER INPUT ----------------
model_choice = st.selectbox(
    "🤖 Select Model",
    options=list(available_models.keys())
)

news_choice = st.selectbox(
    "🗞️ Select News Article",
    options=texts
)

# ---------------- PREDICTION ----------------
if st.button("🔍 Predict"):
    model = available_models[model_choice]

    cleaned_text = clean_text(news_choice)
    vector = tfidf.transform([cleaned_text])

    prediction = model.predict(vector)[0]

    st.subheader("🧠 Prediction Result")

    if prediction.lower() == "real":
        st.success("✅ This news is **REAL**")
    else:
        st.error("🚨 This news is **FAKE**")

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(vector)[0]
      

# ---------------- FOOTER ----------------
st.markdown("---")
st.caption("Built with ❤️ using Streamlit & Machine Learning")
