import pandas as pd
import pickle
import re
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, confusion_matrix

# ---------------- PATHS ----------------
CSV_PATH = Path(r"C:\Users\acer\OneDrive\Documents\project fake news detection\fake_news_dataset (1).csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

# ---------------- TEXT CLEANING ----------------
def clean_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r"http\S+", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

# ---------------- LOAD DATA ----------------
print("Loading dataset...")
df = pd.read_csv(CSV_PATH)

if not {"text", "label"}.issubset(df.columns):
    raise ValueError("CSV must contain 'text' and 'label' columns")

df = df.dropna(subset=["text", "label"])

# 🔥 IMPORTANT: clean text BEFORE training
df["text_clean"] = df["text"].apply(clean_text)

X = df["text_clean"]
y = df["label"]   # keep labels as 'fake' / 'real'

# ---------------- TRAIN TEST SPLIT ----------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ---------------- TF-IDF ----------------
print("Training TF-IDF...")
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words="english"
)

X_train_vec = tfidf.fit_transform(X_train)
X_test_vec = tfidf.transform(X_test)

# save tfidf
with open(MODEL_DIR / "tfidf.pkl", "wb") as f:
    pickle.dump(tfidf, f)

print("TF-IDF saved")

# ---------------- MODELS ----------------
models = {
    "logistic_regression": LogisticRegression(max_iter=1000),
    "naive_bayes": MultinomialNB(),
    "linear_svm": LinearSVC()
}

# ---------------- TRAIN & SAVE ----------------
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train_vec, y_train)

    preds = model.predict(X_test_vec)

    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    print("Confusion Matrix:")
    print(confusion_matrix(y_test, preds))

    # save model
    with open(MODEL_DIR / f"{name}.pkl", "wb") as f:
        pickle.dump(model, f)

    print(f"{name} saved")

    # sanity check
    if hasattr(model, "classes_"):
        print("Classes:", model.classes_)

print("\n✅ All models trained and saved successfully!")
