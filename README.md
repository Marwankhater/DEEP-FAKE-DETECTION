# Deepfake Video Detection

[![tests](https://github.com/Marwankhater/DEEP-FAKE-DETECTION/actions/workflows/tests.yml/badge.svg)](https://github.com/Marwankhater/DEEP-FAKE-DETECTION/actions/workflows/tests.yml)

Scores a short video as real or face-swapped: it samples 16 frames, finds the largest face in each
with MTCNN, scores every crop with an EfficientNet-B0 fine-tuned on
[DFDC](https://ai.meta.com/datasets/dfdc/), and averages the face scores into one verdict for the clip.

Case study: [one verdict per video, not per frame](https://marwankhater.github.io/case-studies/deepfake-detection/). Also on [AI systems on my site](https://marwankhater.github.io/#code). It started as my
graduation project at the Egyptian Russian University (2024, graded Excellent).

## Results

Held-out test set: 61 videos, 976 face crops, from source videos the model never saw in training.
The one test clip where MTCNN found no face is not scored.

| Test set | AUC | Balanced accuracy | F1 (fake) |
|---|---:|---:|---:|
| Per frame | 0.939 | 0.871 | 0.928 |
| Per video (mean of its frames) | **0.967** | **0.900** | 0.951 |

<img src="reports/roc.png" alt="ROC curve on the test videos, AUC 0.967" width="360">

Averaging over a clip lifts AUC from 0.939 to 0.967: single frames are noisy, a whole clip much less
so. Read the numbers with the test set in mind: it holds 8 real videos, so one wrong real clip moves
balanced accuracy by about six points. The threshold tuned on validation (0.28) did slightly worse on
test than 0.5, and is reported as it came out. Full numbers, plots and the training log are in
[`reports/`](reports/README.md).

## How it works

- **Faces, not frames.** DFDC manipulates the face; the rest of the frame is noise for the model.
  Crops keep 25% extra margin around the box, where blending artefacts sit.
- **Split by source video.** Every fake is made from a real clip showing the same person in the same
  room. A random split would put a real clip in training and its fakes in test, and the model could
  score by recognising people and backgrounds. A video and all its fakes always land in the same
  split (`metadata.split_by_group`), which makes the numbers lower and honest.
- **Two-stage transfer.** The head is trained on frozen ImageNet features, then the backbone from
  `block6a` is unfrozen at a tenth of the learning rate. Batch norm stays frozen: batches of 32 faces
  are too small to keep its statistics stable.
- **Imbalance.** About five fakes per real clip, so training uses inverse-frequency class weights and
  the metrics are AUC and balanced accuracy, which "always fake" cannot game.
- **Augmentation.** Flips, JPEG re-compression (quality 60 to 100), small brightness and contrast.
  No crops or rotations, which would move the face edges.

## Running it

Python 3.10 or newer.

```bash
pip install -e ".[dev]"
```

Download DFDC (the 400-clip sample from the Kaggle competition is enough) and point
`data.videos_dirs` in `configs/default.yaml` at the folder that holds `metadata.json`.

```bash
python -m deepfake_detector.extract  --config configs/default.yaml   # split + face crops
python -m deepfake_detector.train    --config configs/default.yaml   # writes runs/.../model.keras
python -m deepfake_detector.evaluate --config configs/default.yaml   # metrics.json, report.md, plots
python -m deepfake_detector.predict  --model runs/efficientnet_b0/model.keras some_clip.mp4
```

Extraction is resumable: videos already done are skipped. On a free Kaggle GPU,
`notebooks/02_train_on_kaggle.ipynb` runs the same steps and zips the model and results.

Web demo (`app/app.py`, Gradio): upload a clip and it shows the verdict and every face it scored.

```bash
pip install -e ".[app]"
MODEL_PATH=runs/efficientnet_b0/model.keras python app/app.py
```

## Tests

```bash
pytest
```

The tests build a miniature DFDC folder of synthetic clips and run extraction, training, evaluation
and prediction end to end with a stand-in face detector, plus unit tests for the split, frame
sampling, cropping and metrics. They run on every push (`.github/workflows/tests.yml`).

## Limits

- Only the largest face in a frame is scored. In a clip where two people appear and the smaller face
  is the swapped one, the clip can be missed.
- The model sees single frames, so it cannot use flicker or unnatural motion between frames.
- DFDC actors were recorded for the dataset. Faces in the wild, other swap methods and heavy filters
  will lower accuracy; treat a score as a screening signal, not proof.

MIT licensed.
