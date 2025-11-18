import os
import joblib
import torch
import gradio as gr
import numpy as np
import lightgbm as lgb
from transformers import AutoTokenizer, AutoModel
from sklearn.feature_extraction.text import TfidfVectorizer


MODEL_DIR = "model"

TFIDF_PATH = os.path.join(MODEL_DIR, "tfidf.pkl")
LGBM_PATH = os.path.join(MODEL_DIR, "lightgbm.txt")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
EMBEDDER_DIR = os.path.join(MODEL_DIR, "embedder")


print("[+] Loading model...")

# TF-IDF
tfidf: TfidfVectorizer = joblib.load(TFIDF_PATH)

# Label encoder
label_encoder = joblib.load(LABEL_ENCODER_PATH)

# LightGBM booster
model = lgb.Booster(model_file=LGBM_PATH)

# HF encoder
tokenizer = AutoTokenizer.from_pretrained(EMBEDDER_DIR)
encoder   = AutoModel.from_pretrained(EMBEDDER_DIR)

print("[+] Model loaded!")


# =========================
# Sentence embedding
# =========================
def embed_sentence(text: str) -> np.ndarray:
    inputs = tokenizer(
        text,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )

    with torch.no_grad():
        outputs = encoder(**inputs)

    token_embeddings = outputs.last_hidden_state
    attention_mask = inputs["attention_mask"].unsqueeze(-1)

    masked = token_embeddings * attention_mask
    sentence_embedding = masked.sum(dim=1) / attention_mask.sum(dim=1)

    return sentence_embedding[0].cpu().numpy()


# =========================
# Prediction
# =========================
def predict(text: str):
    if not text.strip():
        return "Введите текст!", 0.0

    emb = embed_sentence(text).reshape(1, -1)
    tfidf_feat = tfidf.transform([text]).toarray()

    features = np.hstack([emb, tfidf_feat])

    proba = model.predict(features)[0]
    label = label_encoder.inverse_transform([int(proba > 0.5)])[0]

    return label, float(proba)


def ui_predict(text):
    label, proba = predict(text)
    return f"{label} (p={proba:.4f})"


demo = gr.Interface(
    fn=ui_predict,
    inputs=gr.Textbox(label="Введите вопрос"),
    outputs=gr.Textbox(label="Результат"),
    title="Clover Question Classifier",
    description="LightGBM + TF-IDF + Transformer embeddings",
    flagging_mode="never"
)

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7861)
