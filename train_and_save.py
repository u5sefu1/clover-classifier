import os
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
import lightgbm as lgb
from sentence_transformers import SentenceTransformer


# ======================
# 1. SIMPLE TEXT CLEANER
# ======================
def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("\n", " ").replace("\r", " ")
    return " ".join(text.split())


# ======================
# LOAD DATA FROM KAGGLE
# ======================
def load_data():
    train_path = "data/train.csv"
    data_path = "data\data.csv"

    print("[+] Loading data...")
    train = pd.read_csv(train_path, sep=";")
    data = pd.read_csv(data_path, sep=";")

    df = train.merge(data, on="ID", how="left")
    df["Question"] = df["Question"].apply(clean_text)
    return df


# ======================
# CREATE FEATURES
# ======================
def create_features(df, embedder):
    texts = df["Question"].tolist()

    print("[+] TF-IDF fitting...")
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=3
    )
    X_tfidf = tfidf.fit_transform(texts)

    print("[+] Embedding...")
    X_emb = embedder.encode(texts, batch_size=64, show_progress_bar=True)

    X = np.hstack([X_tfidf.toarray(), X_emb])
    return X, tfidf


# ======================
# TRAIN MODEL
# ======================
def train_model(X_train, y_train, X_val, y_val):
    train_set = lgb.Dataset(X_train, y_train)
    val_set = lgb.Dataset(X_val, y_val)

    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.03,
        "num_leaves": 64,
        "feature_fraction": 0.9,
        "bagging_fraction": 0.9,
        "bagging_freq": 3,
        "min_data_in_leaf": 30,
        "max_depth": -1,
        "verbose": -1
    }

    print("[+] Training LightGBM...")
    model = lgb.train(
        params=params,
        train_set=train_set,
        valid_sets=[val_set],
        callbacks=[lgb.early_stopping(50)]
    )

    preds = (model.predict(X_val) > 0.5).astype(int)
    score = f1_score(y_val, preds)
    print(f"[+] Validation F1 = {score:.4f}")

    return model


# ======================
# SAVE ARTIFACTS
# ======================
def save_all(model, tfidf, embedder, label_encoder):
    os.makedirs("model", exist_ok=True)

    print("[+] Saving TF-IDF...")
    joblib.dump(tfidf, "model/tfidf.pkl")

    print("[+] Saving LightGBM model...")
    model.save_model("model/lightgbm.txt")

    print("[+] Saving embedding model...")
    embedder.save("model/embedder")

    print("[+] Saving label encoder...")
    joblib.dump(label_encoder, "model/label_encoder.pkl")

    config = {
        "description": "Clover Question Classification Model",
        "embedder": "sentence-transformers/all-MiniLM-L6-v2",
        "framework": "LightGBM + SBERT",
        "files": [
            "tfidf.pkl",
            "lightgbm.txt",
            "label_encoder.pkl",
            "embedder/"
        ]
    }
    json.dump(config, open("model/config.json", "w"), indent=4)

    print("[+] All model artifacts saved to /model/")


# ======================
# MAIN PIPELINE
# ======================
def main():
    df = load_data()

    print("[+] Encoding labels...")
    le = LabelEncoder()
    y = le.fit_transform(df["Answer"])

    print("[+] Loading SBERT...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    X, tfidf = create_features(df, embedder)

    print("[+] Train/Val split...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )

    model = train_model(X_train, y_train, X_val, y_val)

    save_all(model, tfidf, embedder, le)

    print("\n[✓] Training finished successfully.")
    print("[✓] You can now upload the /model folder to GitHub or HuggingFace.")


if __name__ == "__main__":
    main()
