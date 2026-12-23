"""Finds the most similar images by cosine similarity."""
import sqlite3
from contextlib import closing

import numpy as np

from app.config import DB_PATH, EMBEDDINGS_PATH, TOP_K


class SearchIndex:
    def __init__(self, db_path=DB_PATH, embeddings_path=EMBEDDINGS_PATH):
        self.embeddings = np.load(embeddings_path)
        with closing(sqlite3.connect(db_path)) as db:
            # Row number i in the .npy file belongs to the image with id i.
            self.images = db.execute(
                "SELECT id, filename, label FROM images ORDER BY id"
            ).fetchall()
        if len(self.images) != len(self.embeddings):
            raise RuntimeError("Database and embeddings do not match. Run build_index again.")

    def search(self, query: np.ndarray, k: int = TOP_K) -> list[dict]:
        scores = self.embeddings @ query          # cosine similarity with every image
        best = np.argsort(-scores)[:k]            # highest scores first
        return [
            {
                "id": self.images[i][0],
                "filename": self.images[i][1],
                "label": self.images[i][2],
                "score": round(float(scores[i]), 4),
            }
            for i in best
        ]
