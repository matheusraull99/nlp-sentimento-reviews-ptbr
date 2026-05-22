"""Baixa B2W-Reviews01 do HuggingFace e amostra 5k estratificado."""
from pathlib import Path
import pandas as pd
from datasets import load_dataset

OUT = Path(__file__).resolve().parent.parent / "data"; OUT.mkdir(exist_ok=True)

ds = load_dataset("ruanchaves/b2w-reviews01", split="train")
df = ds.to_pandas()[["review_text", "overall_rating", "product_category"]].dropna()

def label(r): return "negativo" if r <= 2 else "neutro" if r == 3 else "positivo"
df["label"] = df["overall_rating"].apply(label)

amostra = (
    df.groupby(["product_category", "label"], group_keys=False)
      .apply(lambda x: x.sample(min(len(x), 50), random_state=0))
      .sample(n=min(5000, len(df)), random_state=0)
      .reset_index(drop=True)
)
amostra.to_csv(OUT / "reviews.csv", index=False)
print(f"Salvo {len(amostra):,} reviews | dist labels:\n{amostra['label'].value_counts()}")
