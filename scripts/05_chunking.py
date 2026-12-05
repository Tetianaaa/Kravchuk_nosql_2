# Частина 4 — Chunking
# scripts/05_chunking.py

import os
import re
import time
import numpy as np
import pandas as pd
from tqdm import tqdm
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer

load_dotenv()

MODEL_NAME = "allenai/specter2_base"
VECTOR_DIM = 768
CHUNK_SIZE = 60
OVERLAP = 15
BATCH_SIZE = 100

pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
model = SentenceTransformer(MODEL_NAME, device="cpu")
df = pd.read_parquet("data/arxiv_subset.parquet")


# 1. Вибрати 30 статей із найдовшими анотаціями
df["n_words"] = df["abstract"].str.split().str.len()
long_df = df.sort_values("n_words", ascending=False).head(30)
print(f"Обрано 30 статей, довжина анотацій: {long_df['n_words'].min()}–{long_df['n_words'].max()} слів")


# 2. Розбити тексти на чанки двома стратегіями:
fixed_chunks = []
semantic_chunks = []

for _, row in long_df.iterrows():
    meta = {"arxiv_id": row["id"], "title": row["title"],
            "year": int(row["year"]), "category": row["category"]}

    # Fixed-size chunking: фіксована кількість слів з невеликим перекриттям між чанками
    # CHUNK_SIZE слів, крок = CHUNK_SIZE - OVERLAP
    words = row["abstract"].split()
    chunk_num = 0
    for start in range(0, len(words), CHUNK_SIZE - OVERLAP):
        text = " ".join(words[start:start + CHUNK_SIZE])
        fixed_chunks.append({**meta, "text": text, "chunk_num": chunk_num})
        chunk_num += 1
        if start + CHUNK_SIZE >= len(words):
            break

    # Semantic chunking: об’єднання речень до досягнення максимальної кількості слів (CHUNK_SIZE), щоб зберегти зміст
    sentences = re.split(r"(?<=[.!?])\s+", row["abstract"])
    current = ""
    chunk_num = 0
    for sentence in sentences:
        if current and len((current + " " + sentence).split()) > CHUNK_SIZE:
            semantic_chunks.append({**meta, "text": current, "chunk_num": chunk_num})
            chunk_num += 1
            current = sentence
        else:
            current = (current + " " + sentence).strip()
    if current:
        semantic_chunks.append({**meta, "text": current, "chunk_num": chunk_num})

cut_fixed = sum(1 for c in fixed_chunks if not c["text"].endswith((".", "!", "?")))
cut_semantic = sum(1 for c in semantic_chunks if not c["text"].endswith((".", "!", "?")))
print(f"\nFixed-size:  {len(fixed_chunks)} чанків, обрізаних посередині речення: {cut_fixed}")
print(f"Semantic:    {len(semantic_chunks)} чанків, обрізаних посередині речення: {cut_semantic}")

print("\nВплив overlap на кількість fixed-size чанків:")
for overlap in [0, 15, 30]:
    count = 0
    for n in long_df["n_words"]:
        for start in range(0, n, CHUNK_SIZE - overlap):
            count += 1
            if start + CHUNK_SIZE >= n:
                break
    print(f"  overlap={overlap}: {count} чанків")

print("\nПриклад fixed-size чанка:\n ", fixed_chunks[1]["text"])
print("\nПриклад semantic чанка:\n ", semantic_chunks[1]["text"])


# 3–5. Створення окремих індексів для кожного типу чанків, створення ембеддингів, завантаження батчами
for index_name, chunks in [("arxiv-chunks-fixed", fixed_chunks),
                           ("arxiv-chunks-semantic", semantic_chunks)]:
    if index_name not in pc.list_indexes().names():
        pc.create_index(
            name=index_name,
            dimension=VECTOR_DIM,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(index_name)

    print(f"\nЕмбеддинги для {index_name}:")
    embeddings = model.encode([c["text"] for c in chunks], batch_size=64,
                              show_progress_bar=True, normalize_embeddings=True)

    for start in tqdm(range(0, len(chunks), BATCH_SIZE), desc=f"Завантаження в {index_name}"):
        vectors = []
        for i in range(start, min(start + BATCH_SIZE, len(chunks))):
            c = chunks[i]
            vectors.append({
                "id": f"{c['arxiv_id']}_chunk_{c['chunk_num']}",
                "values": embeddings[i].tolist(),
                "metadata": c,
            })
        index.upsert(vectors=vectors)

time.sleep(10)


# 6. Функція пошуку по чанках
def search_chunks(index_name, query):
    index = pc.Index(index_name)
    result = index.query(vector=model.encode(query, normalize_embeddings=True).tolist(),
                         top_k=5, include_metadata=True)
    print(f"\n--- {index_name} ---")
    for m in result["matches"]:
        md = m["metadata"]
        print(f"{m['score']:.3f} | {md['title']} (чанк {int(md['chunk_num'])})")
        print(f"      {md['text'][:150]}...")


test_queries = [
    "neural network training",
    "properties of black holes and gravity",
    "experimental measurement results",
]
for query in test_queries:
    print(f"\n=== Запит: '{query}' ===")
    search_chunks("arxiv-chunks-fixed", query)
    search_chunks("arxiv-chunks-semantic", query)
