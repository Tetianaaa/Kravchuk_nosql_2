# Частина 2 — Завантаження даних і метадані
# scripts/03_load_to_pinecone.py

import os
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec

load_dotenv()

INPUT_PARQUET = "data/arxiv_subset.parquet"
INPUT_EMBEDDINGS = "embeddings/embeddings.npy"
INDEX_NAME = "arxiv-papers"
VECTOR_DIM = 768
BATCH_SIZE = 200   # Pinecone рекомендує батчі до 200 векторів

# Ініціалізація клієнта
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# 1. Створити індекс arxiv-papers у Pinecone, якщо він ще не існує, і підключитися до нього.
if INDEX_NAME not in pc.list_indexes().names():
    pc.create_index(
        name=INDEX_NAME,
        dimension=VECTOR_DIM,
        metric="cosine",
        spec=ServerlessSpec(cloud="aws", region="us-east-1"),
    )
index = pc.Index(INDEX_NAME)

# 2. Завантажуємо дані (data/arxiv_subset.parquet) та ембеддинги (embeddings/embeddings.npy)
df = pd.read_parquet(INPUT_PARQUET)
embeddings = np.load(INPUT_EMBEDDINGS)
print(f"Статей: {len(df)}, ембеддингів: {len(embeddings)}")

# 3–4. Готуємо дані і завантажуємо батчами
for start in tqdm(range(0, len(df), BATCH_SIZE), desc="Завантаження в Pinecone"):
    vectors = []
    for i in range(start, min(start + BATCH_SIZE, len(df))):
        row = df.iloc[i]
        vectors.append({
            "id": f"paper_{i}",
            "values": embeddings[i].tolist(),
            "metadata": {
                "arxiv_id": row["id"],
                "title":    row["title"],
                "abstract": row["abstract"][:500],
                "authors":  row["authors"][:200],
                "year":     int(row["year"]),
                "category": row["category"],
            },
        })
    index.upsert(vectors=vectors)

# 5. Виведення в консоль:
time.sleep(10)
stats = index.describe_index_stats()
print(f"Векторів в індексі: {stats.total_vector_count}")
