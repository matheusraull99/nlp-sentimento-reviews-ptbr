"""Fine-tune BERTimbau para 3 classes (positivo/neutro/negativo)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer,
    EarlyStoppingCallback, Trainer, TrainingArguments,
)
from datasets import Dataset

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "reviews.csv")

LABEL2ID = {"negativo": 0, "neutro": 1, "positivo": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}
df["label_id"] = df["label"].map(LABEL2ID)

train, val = train_test_split(df, test_size=0.2, stratify=df["label_id"], random_state=0)

tok = AutoTokenizer.from_pretrained("neuralmind/bert-base-portuguese-cased")


def to_ds(d):
    ds = Dataset.from_pandas(d[["review_text", "label_id"]].rename(columns={"label_id": "labels"}))
    return ds.map(lambda b: tok(b["review_text"], truncation=True, max_length=160, padding="max_length"), batched=True)


ds_tr, ds_val = to_ds(train), to_ds(val)

model = AutoModelForSequenceClassification.from_pretrained(
    "neuralmind/bert-base-portuguese-cased",
    num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID
)

args = TrainingArguments(
    output_dir=str(ROOT / "models" / "bertimbau"),
    num_train_epochs=3, per_device_train_batch_size=16, per_device_eval_batch_size=32,
    learning_rate=2e-5, weight_decay=0.01,
    eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
    metric_for_best_model="f1_macro", greater_is_better=True, logging_steps=50,
    report_to="none",
)


def compute(p):
    preds = np.argmax(p.predictions, axis=1)
    return {"f1_macro": f1_score(p.label_ids, preds, average="macro")}


trainer = Trainer(
    model=model, args=args, train_dataset=ds_tr, eval_dataset=ds_val,
    compute_metrics=compute, callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()
pred = np.argmax(trainer.predict(ds_val).predictions, axis=1)
print(classification_report([ID2LABEL[i] for i in val["label_id"]], [ID2LABEL[p] for p in pred], digits=3))
