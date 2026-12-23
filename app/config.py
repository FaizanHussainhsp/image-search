"""All settings in one place."""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"        # 500 searchable images
TEST_DIR = DATA_DIR / "test_images"     # 20 images used only for evaluation
DB_PATH = DATA_DIR / "images.db"        # image id, filename, label
EMBEDDINGS_PATH = DATA_DIR / "embeddings.npy"

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
TOP_K = 5
