import os
import joblib
import numpy as np
import lightgbm as lgb
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer


# -----------------------------
# Text cleaning (must match train)
# -----------------------------
def clean_text(text: str) -> str:
    text = str(text).lower().strip()
    text = text.replace("\n", " ").replace("\r", " ")
    return " ".join(text.split())


# -----------------------------
# Load all saved model artifacts
# -----------------------------
class CloverClassifier:
    def __init__(self, model_dir="model"):
        print("[+] Loading artifacts...")

        # LightGBM
        self.lgb_model = lgb.Booster(model_file=os.path.join(model_dir, "lightgbm.txt"))

        # TF-IDF
        self.tfidf: TfidfVectorizer = joblib.load(os.path.join(model_dir, "tfidf.pkl"))

        # SBERT embedder
        self.embedder = SentenceTransformer(os.path.join(model_dir, "embedder"))

        # Label encoder
        self.label_encoder = joblib.load(os.path.join(model_dir, "label_encoder.pkl"))

        print("[+] Model loaded successfully.")

    # --------------------------------
    # Make features for inference
    # --------------------------------
    def _embed(self, texts):
        texts_clean = [clean_text(t) for t in texts]

        tfidf_vectors = self.tfidf.transform(texts_clean).toarray()
        emb_vectors = self.embedder.encode(texts_clean, show_progress_bar=False)

        X = np.hstack([tfidf_vectors, emb_vectors])
        return X

    # --------------------------------
    # Predict class label
    # --------------------------------
    def predict(self, texts):
        if isinstance(texts, str):
            texts = [texts]

        X = self._embed(texts)
        preds_proba = self.lgb_model.predict(X)
        preds = (preds_proba > 0.5).astype(int)
        labels = self.label_encoder.inverse_transform(preds)

        return [
            {
                "input": t,
                "label": lbl,
                "probability": float(prob)
            }
            for t, lbl, prob in zip(texts, labels, preds_proba)
        ]


# =============================
# Example usage
# =============================
if __name__ == "__main__":
    clf = CloverClassifier("model")

    test_questions = [
        "кто написал войну и мир?",
        "какая максимальная выплата в клевер?",
        "сколько будет 2+2?"
    ]

    results = clf.predict(test_questions)

    for r in results:
        print("\n[Q]:", r["input"])
        print(" → label:", r["label"])
        print(" → prob:", round(r["probability"], 4))
