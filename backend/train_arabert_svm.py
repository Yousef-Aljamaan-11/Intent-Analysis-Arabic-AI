import os
import re
import unicodedata
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModel

from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report


# =========================
# 1) تنظيف عربي (نفس فكرتك)
# =========================
ARABIC_STOP_WORDS = {'من', 'في', 'على', 'إلى', 'و', 'أو', 'حيث', 'ل', 'ك', 'ب', 'يا'}

def clean_arabic(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r'[\u0617-\u061A\u064B-\u0652]', '', text)
    text = re.sub(r'[إأآا]', 'ا', text)
    text = re.sub(r'ى', 'ي', text)
    text = re.sub(r'ة', 'ه', text)
    text = re.sub(r'[^\u0600-\u06FF0-9\s\?\!]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    words = [w for w in text.split() if w not in ARABIC_STOP_WORDS and len(w) > 1]
    return ' '.join(words)


# =========================
# 2) AraBERT Embeddings
# =========================
MODEL_NAME = "aubmindlab/bert-base-arabertv02"

device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
bert = AutoModel.from_pretrained(MODEL_NAME).to(device)
bert.eval()

@torch.no_grad()
def embed_texts(texts, batch_size=16, max_length=128):
    """Mean pooling embeddings -> (N, 768)"""
    all_vecs = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i+batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        out = bert(**enc).last_hidden_state  # (B, T, H)
        mask = enc["attention_mask"].unsqueeze(-1)  # (B, T, 1)

        summed = (out * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1)
        mean_pooled = summed / counts  # (B, H)

        all_vecs.append(mean_pooled.detach().cpu().numpy())

    return np.vstack(all_vecs)


# =========================
# 3) تحميل الداتا
# =========================
# ✅ عدّل هذا المسار حسب ملف الداتا عندك
DATA_PATH = "dataset.csv"  # مثال: model/train.csv


# لازم يكون فيه عمودين:
# text,label
df = pd.read_csv(DATA_PATH)

# لو أسماء الأعمدة مختلفة عدّلهم هون:
TEXT_COL = "text"
LABEL_COL = "label"

texts = df[TEXT_COL].astype(str).tolist()
labels = df[LABEL_COL].astype(str).tolist()

# تنظيف
texts_clean = [clean_arabic(t) for t in texts]


# =========================
# 4) Train / Val split
# =========================
X_train, X_val, y_train, y_val = train_test_split(
    texts_clean, labels,
    test_size=0.15,
    random_state=42,
    stratify=labels
)

# =========================
# 5) Embeddings
# =========================
Xtr_vec = embed_texts(X_train)
Xva_vec = embed_texts(X_val)

# =========================
# 6) SVM + Calibration (عشان probabilities)
# =========================
base = LinearSVC()
clf = CalibratedClassifierCV(base, method="sigmoid", cv=3)
clf.fit(Xtr_vec, y_train)

pred = clf.predict(Xva_vec)
print(classification_report(y_val, pred))

# =========================
# 7) Save
# =========================
os.makedirs("model", exist_ok=True)
with open("model/arabert_svm_calibrated.pkl", "wb") as f:
    pickle.dump(clf, f)

print("✅ Saved: model/arabert_svm_calibrated.pkl")
