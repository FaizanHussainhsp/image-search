"""Measures average Precision@5 on the 20 test images and lists the weakest searches."""
from PIL import Image

from app.config import TEST_DIR
from app.features import FeatureExtractor
from app.search import SearchIndex

K = 5


def precision_at_k(true_label: str, results: list[dict]) -> float:
    """Share of the results that have the same class as the test image."""
    return sum(r["label"] == true_label for r in results) / len(results)


def evaluate(extractor, index) -> list[tuple[str, float, list[dict]]]:
    rows = []
    for path in sorted(TEST_DIR.glob("*.png")):
        true_label = path.stem.rsplit("_", 1)[0]
        results = index.search(extractor.extract([Image.open(path)])[0], k=K)
        rows.append((path.name, precision_at_k(true_label, results), results))
    return rows


if __name__ == "__main__":
    rows = evaluate(FeatureExtractor(), SearchIndex())
    print(f"| Test image | Precision@{K} | Returned classes |\n|---|---|---|")
    for name, precision, results in rows:
        print(f"| {name} | {precision:.1f} | {', '.join(r['label'] for r in results)} |")
    average = sum(precision for _, precision, _ in rows) / len(rows)
    print(f"\nAverage Precision@{K} over {len(rows)} images: {average:.3f}")

    print("\nWeakest searches (look at these images for the failure cases):")
    for name, precision, results in sorted(rows, key=lambda row: row[1])[:4]:
        print(f"{name}  P@{K}={precision:.1f}")
        for r in results:
            print(f"    {r['score']:.4f}  {r['filename']}")
