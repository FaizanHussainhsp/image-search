"""Turns images into feature vectors (embeddings) with a pretrained CLIP model."""
import numpy as np
import open_clip
import torch
from PIL import Image

from app.config import MODEL_NAME, PRETRAINED


class FeatureExtractor:
    def __init__(self, model_name: str = MODEL_NAME, pretrained: str | None = PRETRAINED):
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model.eval()  # inference mode: we never train the model

    def extract(self, images: list[Image.Image]) -> np.ndarray:
        """Return one unit-length vector per image, shape (n_images, 512)."""
        batch = torch.stack([self.preprocess(img.convert("RGB")) for img in images])
        with torch.no_grad():
            vectors = self.model.encode_image(batch)
        # With length 1, the dot product of two vectors IS their cosine similarity.
        vectors = vectors / vectors.norm(dim=-1, keepdim=True)
        return vectors.numpy().astype("float32")
