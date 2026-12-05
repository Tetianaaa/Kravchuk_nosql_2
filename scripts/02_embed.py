# 1.3. Отримання ембеддингів
# scripts/02_embed.py

import os
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

INPUT_FILE  = "data/arxiv_subset.parquet"
OUTPUT_FILE = "embeddings/embeddings.npy"
MODEL_NAME  = "allenai/specter2_base"

# 1. Завантажити датасет із файлу data/arxiv_subset.parquet з використанням бібліотеки pandas
df = pd.read_parquet(INPUT_FILE)

# 2. Підготувати тексти для кодування (у форматі: title + " [SEP] " + abstract)
texts = (df["title"] + " [SEP] " + df["abstract"]).tolist()

# 3. Згенерувати ембеддинги текстів за допомогою моделі allenai/specter2_base з бібліотеки sentence-transformers
model = SentenceTransformer(MODEL_NAME, device="cpu")

# 4. Закодувати всі тексти в ембеддинги: батчами, з прогресом і нормалізацією
embeddings = model.encode(
    texts,
    batch_size=64,
    show_progress_bar=True,
    normalize_embeddings=True,
)

# 5. Виведення в консоль:
print(f"Оброблено текстів: {len(texts)}")
print(f"Розмірність ембеддингів: {embeddings.shape[1]}")
print(f"Норма першого ембеддингу: {np.linalg.norm(embeddings[0]):.4f}")

# 6–7. Зберігаємо + створюємо директорію (якщо її немає)
os.makedirs("embeddings", exist_ok=True)
np.save(OUTPUT_FILE, embeddings)
print(f"Збережено в {OUTPUT_FILE}")
