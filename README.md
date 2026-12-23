# Image Similarity Search

A small web application. The user uploads an image, and the system shows the 5 most similar images from a dataset of 500.

## How it works

1. A pretrained CLIP model (ViT-B/32) turns each dataset image into a vector of 512 numbers.
2. The vectors are saved in `data/embeddings.npy`. Image ids, filenames and labels are saved in SQLite.
3. An uploaded image goes through the same model, and its vector is compared with all 500 by cosine similarity.
4. The 5 highest scores are returned.

The model runs locally. No hosted AI API is used, and no model was trained.

The full design is in [docs/design.pdf](docs/design.pdf).

## Setup

Use Python 3.12. Intel Macs need 3.12 or older, because PyTorch no longer supports them on newer versions.

```
python3.12 -m venv .venv         # Windows: py -3.12 -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.prepare_data     # downloads CIFAR-10 and saves the images
python -m scripts.build_index      # downloads CLIP and computes the vectors
uvicorn app.main:app
```

Open http://localhost:8000 for the web page, or http://localhost:8000/docs for the API documentation.

The first run downloads about 170 MB for CIFAR-10 and 600 MB for CLIP.

On Windows, if you see `DLL load failed while importing _C`, install the [Microsoft Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart the computer.

I tested the project on an Intel Mac and on Windows, both with Python 3.12.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/search` | Accepts an image in the form field `file` and returns the 5 most similar images with scores |
| GET | `/images/{filename}` | Returns a dataset image |
| GET | `/health` | Shows that the server is running and how many images are indexed |

Errors from `/search`:

| Code | Reason |
|---|---|
| 400 | The file is empty or is not a valid JPG, PNG or WebP image |
| 413 | The file is larger than 5 MB |
| 422 | No file was sent |

## Dataset

- **Search dataset:** 500 images from the CIFAR-10 training split, 50 from each of the 10 classes.
- **Test images:** 20 images from the CIFAR-10 test split, 2 from each class. None of them are in the search dataset.

Images are chosen with a fixed random seed, so the same images are selected on every run.

## Evaluation

Run it with `python -m scripts.evaluate`.

**Average Precision@5 over 20 test images: 0.930**

Choosing images at random would score about 0.10, because there are 10 equally sized classes.

| Test image | Precision@5 | Returned classes |
|---|---|---|
| bird_00.png | 0.4 | bird, frog, frog, frog, bird |
| frog_00.png | 0.4 | cat, cat, cat, frog, frog |
| dog_00.png | 0.8 | cat, dog, dog, dog, dog |
| The other 17 images | 1.0 | All 5 results have the correct class |

With only 20 test images, this is a rough estimate. One image can change the average by up to 0.05.

![Failure cases](failures.png)

The first image in each row is the test image. The other three are its wrong results.

### Failure 1: bird_00.png

Three of the five results were frogs (`frog_30`, `frog_49`, `frog_09`).

The first idea was that the background caused this, because the bird stands beside dark water, rocks and green leaves, where frogs are also often photographed. To test it, I cropped the image to the bird and searched again. The result got worse: all five results were frogs, and Precision@5 fell from 0.4 to 0.0. So the background is probably not the main cause.

Likely reason: the bird itself looks like a frog to the model. It is small, with a dark back and a yellow belly, and at this resolution its beak, legs and feathers are hardly visible. The test has a limit: the crop is only 19×19 pixels, so it also has less detail than the original.

### Failure 2: frog_00.png

The top three results were cats (`cat_14`, `cat_00`, `cat_05`). The two frogs came fourth and fifth.

Likely reason: this frog is unusual. It is orange-brown with dark markings instead of green, and its long legs are spread out. The cats have similar brown colours, and `cat_05` also has a green background. At 32×32 pixels, skin and fur are hard to tell apart.

## Limitations

- CIFAR-10 images are only 32×32 pixels, so small details are lost before the model sees them.
- Every search compares the upload with all images. This is fast for 500 images, but millions would need an approximate index such as FAISS.
- The system always returns 5 results, even when nothing in the dataset is similar.

## Use of AI tools

I used Claude (Anthropic) to plan the system, write the code, draft this README and the design document, and help analyse the failure cases. I ran the system, the evaluation and the crop test on my own computer.
