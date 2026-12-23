"""Quick check: python -m scripts.try_search data/test_images/cat_00.png"""
import sys

from PIL import Image

from app.features import FeatureExtractor
from app.search import SearchIndex

if __name__ == "__main__":
    query = FeatureExtractor().extract([Image.open(sys.argv[1])])[0]
    for result in SearchIndex().search(query):
        print(f"{result['score']:.4f}  {result['label']:<12} {result['filename']}")
