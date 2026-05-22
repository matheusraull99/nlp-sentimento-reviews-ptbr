# NLP — Análise de Sentimento de Reviews (PT-BR)

Classificação de sentimento (positivo / neutro / negativo) em reviews de e-commerce em português brasileiro. Compara **3 abordagens**:

1. **Baseline clássico**: TF-IDF + Logistic Regression
2. **Embeddings + LR**: sentence-transformers (`paraphrase-multilingual-MiniLM-L12-v2`) → LogReg
3. **Fine-tuning leve**: BERTimbau (`neuralmind/bert-base-portuguese-cased`) com head classificador

Mostra que **abordagem certa depende do dataset**: com 5k reviews, BERTimbau ganha pouco do TF-IDF e custa 30x mais inferência.

## Stack

- transformers 4.40+
- sentence-transformers 2.7+
- scikit-learn
- pandas, datasets

## Como rodar

```bash
pip install -r requirements.txt
python src/baixar_dataset.py       # B2W reviews (público no HF datasets)
python src/tfidf_baseline.py
python src/embedding_classifier.py
python src/finetune_bertimbau.py   # GPU recomendado
python src/comparar.py             # tabela comparativa
```

## Dataset

[B2W-Reviews01](https://huggingface.co/datasets/ruanchaves/b2w-reviews01) — 130k+ reviews reais em PT-BR. Para o exemplo usamos uma amostra estratificada de 5k.

Labels derivadas:

```
rating 1-2 → negativo
rating 3   → neutro
rating 4-5 → positivo
```

## Métricas comparadas

| Modelo | F1 macro | F1 negativo | Latência p99 | Custo treino |
|---|---|---|---|---|
| TF-IDF + LR | ~0.72 | 0.65 | 2 ms | 8 s CPU |
| Embeddings + LR | ~0.76 | 0.70 | 35 ms | 1 min CPU |
| BERTimbau fine-tuned | ~0.81 | 0.76 | 80 ms (GPU) / 600 ms (CPU) | 10 min GPU |

**Conclusão**: pra apps onde latência importa (chatbot, moderation), TF-IDF é "good enough". Pra batch noturno de classificação retroativa, BERTimbau vale o custo.

## Pré-processamento PT-BR

Diferente do inglês:

- **Não fazer stemming agressivo**: "estava" → "estav" perde mais nuance que ajuda
- **Acentos preservados** em embeddings; opcionalmente removidos no TF-IDF
- **Negação composta** ("não gostei", "não recomendo") — `ngram_range=(1, 2)` é obrigatório no TF-IDF
- **Emojis preservados**: viraram features no embedding moderno

## Decisões técnicas

- **Estratificação por categoria de produto + rating**: o B2W tem desbalanço de categorias. Splits ingênuos vazam.
- **Class weights** na LogReg pra balancear rating 3 (minoritária).
- **Early stopping** no fine-tune via `EarlyStoppingCallback` (patience=2).
- **Confusion matrix interativa** salva em `out/cm.html` (Plotly) pra apresentação a stakeholder.

## Próximos passos

- Aspect-based sentiment (extrair entidades + sentimento por aspecto: "tela ótima mas bateria ruim")
- Active learning: priorizar reviews ambíguos pra anotação humana
