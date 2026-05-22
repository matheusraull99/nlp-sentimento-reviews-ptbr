"""Embeddings multilingual + LogReg."""
from pathlib import Path
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "reviews.csv")

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
emb = model.encode(df["review_text"].tolist(), show_progress_bar=True, batch_size=64)

X_tr, X_te, y_tr, y_te = train_test_split(emb, df["label"], test_size=0.2, stratify=df["label"], random_state=0)
clf = LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1).fit(X_tr, y_tr)
print(classification_report(y_te, clf.predict(X_te), digits=3))
