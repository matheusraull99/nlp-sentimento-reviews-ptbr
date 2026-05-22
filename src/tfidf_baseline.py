"""TF-IDF (1,2) + LogReg com class_weight."""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "reviews.csv")
X_tr, X_te, y_tr, y_te = train_test_split(df["review_text"], df["label"], test_size=0.2, stratify=df["label"], random_state=0)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30_000, sublinear_tf=True)),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", n_jobs=-1)),
])
pipe.fit(X_tr, y_tr)
print(classification_report(y_te, pipe.predict(X_te), digits=3))
