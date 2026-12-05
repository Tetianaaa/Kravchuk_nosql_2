# Частина 3 — Пошукові запити
# scripts/04_search.py

import os
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from pinecone import Pinecone
from sentence_transformers import SentenceTransformer

load_dotenv()

INDEX_NAME = "arxiv-papers"
MODEL_NAME = "allenai/specter2_base"
TOP_K = 5

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
index = pc.Index(INDEX_NAME)
model = SentenceTransformer(MODEL_NAME, device="cpu")
df = pd.read_parquet("data/arxiv_subset.parquet")  # для отримання повного abstract


# 2. Кодування запиту в ембеддинг
def encode_query(text):
    return model.encode(text, normalize_embeddings=True)


# 3. Чистий семантичний пошук
query = "teaching machines to recognize objects in pictures"
print(f"\n=== 1. Семантичний пошук: '{query}' ===")
result = index.query(vector=encode_query(query).tolist(), top_k=TOP_K, include_metadata=True)
for m in result["matches"]:
    md = m["metadata"]
    print(f"\n{m['score']:.3f} | {md['title']}")
    print(f"      {md['category']} | {int(md['year'])}")
    print(f"      {md['abstract'][:200]}...")


# 4. Пошук з фільтрацією
query_rl = "reinforcement learning agent learns a policy from rewards"

# приклад A: статті по reinforcement learning за останні 5 років і категорія cs.LG
print(f"\n=== A. '{query_rl}' | cs.LG, рік >= 2021 ===")
result = index.query(
    vector=encode_query(query_rl).tolist(),
    top_k=TOP_K,
    include_metadata=True,
    filter={"category": {"$eq": "cs.LG"}, "year": {"$gte": 2021}},
)
for m in result["matches"]:
    md = m["metadata"]
    print(f"{m['score']:.3f} | {int(md['year'])} | {md['category']} | {md['title']}")

# приклад B: більш старі статті (до 2015 року), будь-яка категорія
print(f"\n=== B. '{query_rl}' | рік < 2015, будь-яка категорія ===")
result = index.query(
    vector=encode_query(query_rl).tolist(),
    top_k=TOP_K,
    include_metadata=True,
    filter={"year": {"$lt": 2015}},
)
for m in result["matches"]:
    md = m["metadata"]
    print(f"{m['score']:.3f} | {int(md['year'])} | {md['category']} | {md['title']}")


# 5. Порівняння метрик на локальних ембеддингах
embeddings = np.load("embeddings/embeddings.npy")
q = encode_query(query)

cosine = embeddings @ q / (np.linalg.norm(embeddings, axis=1) * np.linalg.norm(q))
dot    = embeddings @ q
l2     = np.linalg.norm(embeddings - q, axis=1)

top_cosine = np.argsort(-cosine)[:TOP_K]
top_dot    = np.argsort(-dot)[:TOP_K]
top_l2     = np.argsort(l2)[:TOP_K]

print(f"\n=== 3. Порівняння метрик: '{query}' ===")
print("\n--- Cosine similarity ---")
for i in top_cosine:
    print(f"{cosine[i]:.4f} | {df.iloc[i]['title']}")
print("\n--- Dot product ---")
for i in top_dot:
    print(f"{dot[i]:.4f} | {df.iloc[i]['title']}")
print("\n--- L2 distance ---")
for i in top_l2:
    print(f"{l2[i]:.4f} | {df.iloc[i]['title']}")

print(f"\nТоп-5 cosine == dot product: {list(top_cosine) == list(top_dot)}")
print(f"Топ-5 cosine == L2:          {list(top_cosine) == list(top_l2)}")
