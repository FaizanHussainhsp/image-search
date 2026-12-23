"""Computes an embedding for every dataset image and stores ids and labels in SQLite."""
import sqlite3
from contextlib import closing

import numpy as np
from PIL import Image

from app.config import DB_PATH, EMBEDDINGS_PATH, IMAGES_DIR
from app.features import FeatureExtractor

BATCH_SIZE = 32


def build(extractor) -> int:
    paths = sorted(IMAGES_DIR.glob("*.png"))
    if not paths:
        raise SystemExit("No images found. Run scripts.prepare_data first.")
    batches = []
    for start in range(0, len(paths), BATCH_SIZE):
        images = [Image.open(p) for p in paths[start:start + BATCH_SIZE]]
        batches.append(extractor.extract(images))
        print(f"{min(start + BATCH_SIZE, len(paths))}/{len(paths)} images done")
    np.save(EMBEDDINGS_PATH, np.concatenate(batches))

    rows = [(i, p.name, p.stem.rsplit("_", 1)[0]) for i, p in enumerate(paths)]
    with closing(sqlite3.connect(DB_PATH)) as db, db:
        db.execute("DROP TABLE IF EXISTS images")
        db.execute("CREATE TABLE images (id INTEGER PRIMARY KEY, filename TEXT NOT NULL UNIQUE, label TEXT NOT NULL)")
        db.executemany("INSERT INTO images VALUES (?, ?, ?)", rows)
    return len(rows)


if __name__ == "__main__":
    print(f"Index ready: {build(FeatureExtractor())} images")
