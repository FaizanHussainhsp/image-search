"""REST API and web page for image similarity search."""
from contextlib import asynccontextmanager
from io import BytesIO

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from app.config import BASE_DIR, IMAGES_DIR
from app.features import FeatureExtractor
from app.search import SearchIndex

MAX_FILE_SIZE = 5 * 1024 * 1024  # 5 MB
ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model and index once at startup, not on every request.
    app.state.extractor = FeatureExtractor()
    app.state.index = SearchIndex()
    yield


app = FastAPI(title="Image Similarity Search", lifespan=lifespan)
app.mount("/images", StaticFiles(directory=IMAGES_DIR, check_dir=False), name="images")


def read_image(data: bytes) -> Image.Image:
    """Turn uploaded bytes into an image, or raise a clear HTTP error."""
    if not data:
        raise HTTPException(400, "The file is empty.")
    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(413, "The file is too large. The limit is 5 MB.")
    try:
        # Pillow checks the real content, so a renamed .txt file is rejected too.
        image = Image.open(BytesIO(data), formats=ALLOWED_FORMATS)
        image.load()
        return ImageOps.exif_transpose(image).convert("RGB")
    except Exception:
        raise HTTPException(400, "This is not a valid JPG, PNG or WebP image.")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(BASE_DIR / "app" / "static" / "index.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "images": len(request.app.state.index.images)}


@app.post("/search")
def search(request: Request, file: UploadFile):
    """Return the 5 dataset images most similar to the uploaded image."""
    image = read_image(file.file.read(MAX_FILE_SIZE + 1))
    query = request.app.state.extractor.extract([image])[0]
    results = request.app.state.index.search(query)
    for result in results:
        result["url"] = f"/images/{result['filename']}"
    return {"results": results}
