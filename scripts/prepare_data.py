"""Saves 500 CIFAR-10 training images (50 per class) and 20 test images (2 per class)."""
import random
import shutil

from torchvision.datasets import CIFAR10

from app.config import DATA_DIR, IMAGES_DIR, TEST_DIR

SEED = 42  # fixed seed: everyone who runs this gets the same images


def save_images(dataset, per_class: int, folder) -> None:
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    rng = random.Random(SEED)
    for class_id, label in enumerate(dataset.classes):
        positions = [i for i, target in enumerate(dataset.targets) if target == class_id]
        for n, i in enumerate(rng.sample(positions, per_class)):
            image, _ = dataset[i]
            image.save(folder / f"{label}_{n:02d}.png")


if __name__ == "__main__":
    raw = DATA_DIR / "raw"
    # Separate CIFAR-10 splits, so no test image can be in the search dataset.
    save_images(CIFAR10(raw, train=True, download=True), 50, IMAGES_DIR)
    save_images(CIFAR10(raw, train=False, download=True), 2, TEST_DIR)
    print(f"Saved {len(list(IMAGES_DIR.iterdir()))} search images "
          f"and {len(list(TEST_DIR.iterdir()))} test images")
