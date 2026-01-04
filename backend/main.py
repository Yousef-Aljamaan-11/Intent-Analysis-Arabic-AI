from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware

from scipy.sparse import hstack
import pickle
import uvicorn
import re
import unicodedata
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


# =========================================================
# 1) Sentence Splitter (AI timeline)
# =========================================================
def split_arabic_sentences(text: str):
    """
    تقسيم النص العربي إلى جمل (مناسب لـ AI MODE timeline)
    - يقسم على: . ! ? (مع دعم ؟ …)
    - يرجع جمل طولها كلمتين أو أكثر
    """
    if not text or not text.strip():
        return []

    text = text.strip()
    text = text.replace("؟", "?").replace("!", "!").replace("…", ".")

    # إضافة مسافة بعد علامات الترقيم لو ملزقة
    text = re.sub(r'([.!?])([^\s])', r'\1 \2', text)

    # تقسيم
    sentences = re.split(r'[.!?]+\s*', text)

    # تنظيف + فلترة
    sentences = [s.strip() for s in sentences if s.strip() and len(s.split()) >= 2]
    return sentences


# =========================================================
# 2) Text Cleaning (for SVM regular mode)
# =========================================================
ARABIC_STOP_WORDS = {'من', 'في', 'على', 'إلى', 'و', 'أو', 'حيث', 'ل', 'ك', 'ب', 'يا'}

def clean_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)   # إزالة التشكيل
    text = re.sub(r'[إأآا]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'[^\u0600-\u06FF0-9\s\?\!]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [w for w in text.split() if w not in ARABIC_STOP_WORDS and len(w) > 1]
    return ' '.join(words)


# =========================================================
# 3) Load Models
# =========================================================
# --- Regular mode TFIDF + SVM ---
svm_regular = pickle.load(open("model/best_model_ultra.pkl", "rb"))
tfidf_word  = pickle.load(open("model/tfidf_word.pkl", "rb"))
tfidf_char  = pickle.load(open("model/tfidf_char.pkl", "rb"))

# --- AI mode Hybrid: AraBERT embeddings + SVM ---
# هذا الملف أنت طلعته من التدريب ✅
svm_arabert = pickle.load(open("model/arabert_svm_calibrated.pkl", "rb"))

# Labels (نفس ترتيب الـ classes)
INTENT_LABELS = list(svm_regular.classes_)


# =========================================================
# 4) AraBERT Feature Extractor (Embeddings فقط)
# =========================================================
ARABERT_MODEL_NAME = "aubmindlab/bert-base-arabertv02"

device = "cuda" if torch.cuda.is_available() else "cpu"

arabert_tokenizer = AutoTokenizer.from_pretrained(ARABERT_MODEL_NAME)
arabert_encoder   = AutoModel.from_pretrained(ARABERT_MODEL_NAME).to(device)
arabert_encoder.eval()

@torch.no_grad()
def arabert_embed(texts: list[str]) -> np.ndarray:
    """
    يرجع embeddings shape: (N, hidden_size)
    Mean pooling على آخر طبقة
    """
    encoded = arabert_tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    outputs = arabert_encoder(**encoded)  # last_hidden_state
    emb = outputs.last_hidden_state.mean(dim=1)  # (N, hidden)
    return emb.detach().cpu().numpy()


# =========================================================
# 5) FastAPI
# =========================================================
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class TextInput(BaseModel):
    text: str
    mode: str = "regular"          # regular | ai
    analysis_type: str = "global"  # global | timeline


# =========================================================
# 6) Helpers for Predictions
# =========================================================
def predict_regular(text: str):
    cleaned = clean_arabic(text)

    w = tfidf_word.transform([cleaned])
    c = tfidf_char.transform([cleaned])
    feats = hstack([w, c])

    proba = svm_regular.predict_proba(feats)[0]
    classes = svm_regular.classes_

    ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
    intent, conf = ranked[0]

    return {
        "mode": "regular",
        "input": text,
        "cleaned": cleaned,
        "intent": intent,
        "confidence": round(float(conf) * 100, 2),
        "top_predictions": [
            {"label": lbl, "score": round(float(score) * 100, 2)}
            for lbl, score in ranked[:3]
        ]
    }


def predict_ai_global(text: str):
    emb = arabert_embed([text])  # (1, hidden)

    proba = svm_arabert.predict_proba(emb)[0]
    classes = svm_arabert.classes_

    ranked = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)
    intent, conf = ranked[0]

    return {
        "mode": "ai",
        "analysis_type": "global",
        "input": text,
        "intent": intent,
        "confidence": round(float(conf) * 100, 2),
        "top_predictions": [
            {"label": lbl, "score": round(float(score) * 100, 2)}
            for lbl, score in ranked[:3]
        ]
    }


def predict_ai_timeline(text: str):
    sentences = split_arabic_sentences(text)

    # لو كلمة واحدة أو جملة قصيرة → نخليها جملة واحدة
    if len(sentences) == 0:
        sentences = [text.strip()]

    # Embeddings للجمل كلها دفعة وحدة (أسرع)
    embs = arabert_embed(sentences)  # (N, hidden)

    probas = svm_arabert.predict_proba(embs)  # (N, num_classes)
    classes = list(svm_arabert.classes_)

    timeline = []
    intent_scores = {}  # مجموع الثقة لكل intent

    for i, sent in enumerate(sentences):
        p = probas[i]
        best_idx = int(np.argmax(p))
        intent = classes[best_idx]
        conf = float(p[best_idx]) * 100

        timeline.append({
            "sentence": sent,
            "intent": intent,
            "confidence": round(conf, 2),
            "top_predictions": [
                {"label": classes[j], "score": round(float(p[j]) * 100, 2)}
                for j in np.argsort(p)[::-1][:3]
            ]
        })

        intent_scores[intent] = intent_scores.get(intent, 0.0) + conf

    dominant_intent = max(intent_scores.items(), key=lambda x: x[1])[0]

    return {
        "mode": "ai",
        "analysis_type": "timeline",
        "input": text,
        "sentences_count": len(sentences),
        "dominant_intent": dominant_intent,
        "timeline": timeline
    }


# =========================================================
# 7) Endpoint
# =========================================================
@app.post("/predict")
def predict_intent(data: TextInput):
    mode = (data.mode or "regular").lower().strip()
    analysis_type = (data.analysis_type or "global").lower().strip()

    # REGULAR
    if mode == "regular":
        return predict_regular(data.text)

    # AI
    if analysis_type == "timeline":
        return predict_ai_timeline(data.text)

    # default AI global
    return predict_ai_global(data.text)


# =========================================================
# Run
# =========================================================
if __name__ == "__main__":
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
