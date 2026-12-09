from pathlib import Path
from typing import Optional

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

RAG_DIR = Path("data/processed/rag")
EMBED_MODEL_NAME = "BAAI/bge-small-en-v1.5"


class ReviewRetriever:
    def __init__(self, rag_dir: Path = RAG_DIR):
        import os
        self.index = faiss.read_index(str(rag_dir / "reviews.faiss"))
        self.meta = pd.read_parquet(rag_dir / "reviews_meta.parquet")
        use_cuda = torch.cuda.is_available() and os.getenv("DB_BACKEND", "postgres") != "duckdb"
        device = "cuda" if use_cuda else "cpu"
        self.model = SentenceTransformer(EMBED_MODEL_NAME, device=device)

    def search(
        self,
        query: str,
        top_k: int = 6,
        city: Optional[str] = None,
        pricing_tier: Optional[str] = None,
    ) -> pd.DataFrame:
        # BGE models use a short instruction prefix for queries
        q_text = f"Represent this sentence for searching relevant passages: {query}"
        q_vec = self.model.encode(
            [q_text],
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype("float32")

        # Over-fetch if filtering by city or pricing_tier
        fetch_k = top_k * 20 if (city or pricing_tier) else top_k
        scores, indices = self.index.search(q_vec, min(fetch_k, len(self.meta)))

        hits = self.meta.iloc[indices[0]].copy()
        hits["similarity"] = np.round(scores[0], 4)

        if city and city != "All":
            hits = hits[hits["city_name"].str.lower() == city.lower()]
        if pricing_tier and pricing_tier != "All":
            hits = hits[hits["pricing_tier"].str.lower() == pricing_tier.lower()]

        return hits.head(top_k).reset_index(drop=True)


if __name__ == "__main__":
    retriever = ReviewRetriever()
    sample = retriever.search(
        "guests complaining about noise, cleanliness, or parking issues",
        top_k=5,
        city="Seattle",
    )
    for i, row in sample.iterrows():
        print(
            f"\n[{i+1}] score={row['similarity']} | {row['city_name']} - {row['neighbourhood_cleansed']} "
            f"| ${row['price_usd']:.0f} ({row['pricing_tier']}) | date={row['review_date']}"
        )
        print(f"    {row['comments_clean'][:220]}...")
