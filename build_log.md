# Build log — Cotton Leaf Flask App (topic 63)

## Step 1 — Model saved (5 Dec 2026, ~19:00 PKT)

- Source: `features.csv` in the topic-63 work folder — 1,149 rows, 227
  feature columns (f0–f226) + `inventory_key`. Labels/splits rebuilt
  from the original notebook's exact inventory + dedupe + split logic
  (md5 dup groups, keep first; train_test_split 70/30 then 50/50,
  stratify, random_state 42).
- Inventory key verified: `a37657229c6bde49d29eaec6d6ee139b` matches
  `features.csv`. 0 NaN values, 0 constant feature columns.
- Splits: train 804 / val 172 / test 173.
- Retrained RandomForest (300 trees, class_weight=balanced_subsample,
  seed 42) on the TRAIN split only, StandardScaler fitted on train only.
- Retrained model reproduces the published headline exactly:
  - test accuracy **0.9191** (n=173), test macro-F1 **0.9203**
  - train accuracy 1.0
  - CV (5-fold StratifiedKFold, train only): folds
    0.9441 / 0.9627 / 0.8944 / 0.9441 / 0.9062, mean **0.9303 ± 0.0257**
    (local scikit-learn 1.9.1; published run scored CV 0.9328 with 1.6.1)
  - Per-class test recall: Alternaria 0.9231, Bacterial Blight 0.7241,
    Fusarium 0.9375, Healthy 1.0000, Verticillium 0.9773.
- Saved: `model.pkl` 4,915,019 bytes (~4.7 MB), `scaler.pkl` 5,873 bytes,
  `classes.json` (5 classes, alphabetical order).
- **Model size decision: saved-pkl design.** model.pkl is 4.7 MB, far
  under the 25 MB web-upload cap — no train-at-startup needed. The app
  ships the pkl and loads it lazily on first prediction. `train_data.csv`
  (features + label + split, 4.5 MB) and `labels.csv` are kept in the
  folder as build artifacts, not needed at runtime.
- Retrain time: ~3 min wall (mostly md5 hashing of the 1,373 images).

## Step 2 — Feature extraction module

- `features.py` is the EXACT extraction code from the original notebook:
  RGB/HSV/LAB means+stds (18), 16-bin RGB histograms (48), green/yellow/
  brown leaf fractions (3), LBP uniform P=8 R=1 histogram (10), HOG
  orientations=9, 32x32 cells (144), sobel edge fraction, sharpness,
  brightness, contrast (4) = 227 features, same order as `features.csv`.
  No OpenCV used — scikit-image + Pillow only.
- Verification (`verify_features.py`): 5 images, one per class from the
  test split, pulled from the dataset zip with `unzip -p` (whole zip
  never extracted):
  - Alternaria Leaf Spot: max diff 0.00e+00, predicted correct
  - Bacterial Blight: max diff 0.00e+00, predicted correct
  - Fusarium Wilt: max diff 0.00e+00, predicted correct
  - Healthy Leaf: max diff 0.00e+00, predicted correct
  - Verticillium Wilt: max diff 0.00e+00, predicted correct
  - Worst max abs diff: **0.00e+00**; model predictions **5/5 correct**.
- Note: the dataset images were already extracted in the work folder
  (6,336 files); the zip was only used for the verification pulls.

## Step 3 — Flask app

- `app.py`: GET `/` (upload form), POST `/predict` (upload → extract →
  predict → result page), GET `/health`. Upload cap 10 MB. Model loads
  lazily on first prediction.
- Result page: predicted class, confidence, per-class probability table
  with bars, plus honest notes (label noise ~200/1,149, Bacterial Blight
  recall 0.7241, research demo not a diagnostic, single-site photos).
- `requirements.txt`: flask 3.1.3, gunicorn 27.0.1, scikit-learn 1.9.1,
  scikit-image 0.26.0, numpy 2.5.5, pillow 13.0.0 — all pinned versions
  verified to exist on PyPI. scikit-learn pinned to 1.9.1 because the
  pickle was created with it. No OpenCV (not needed).
- `render.yaml`: free web service, `gunicorn app:app --workers 1
  --threads 2 --timeout 120`, health check `/health`.
- No secrets or API keys anywhere. The word "Kaggle" appears nowhere in
  the app UI, README, or code (the two build scripts read the work
  folder from the `COTTON_WORK_DIR` env var instead of a hardcoded path).

## Step 4 — Local test (Flask dev server, 5 Dec 2026 ~19:10 PKT)

- `/health` → `ok`; index page renders with the upload form.
- 3 curl uploads (test-split images, pulled from the zip):
  1. Alternaria Leaf Spot (true) → **Alternaria Leaf Spot, 88.3%** — correct
  2. Bacterial Blight (true) → **Bacterial Blight, 56.7%** — correct
     (low confidence, as expected for the weakest class)
  3. Healthy Leaf (true) → **Healthy Leaf, 96.7%** — correct
  - Result: **3/3 correct**. Per-class probability tables render.
- Error path tested: POST with no file returns the form with
  "Please choose an image file first."
- App memory after model load: ~213 MB RSS (single worker) — inside the
  Render free tier's 512 MB. First prediction takes a few seconds while
  the model loads; later predictions are fast.

## Files in ~/workspace/cotton-leaf-flask-app/ (9.4 MB total)

- app.py, features.py, train_model.py, verify_features.py
- model.pkl (4.7 MB), scaler.pkl, classes.json
- train_data.csv, labels.csv (build artifacts)
- requirements.txt, render.yaml, README.md, .gitignore, build_log.md
- templates/index.html, templates/result.html, static/style.css

## For the parent (not done here)

- NOT deployed, NO GitHub repo created. Parent handles: GitHub upload
  of this folder, then Render free web service creation from the repo
  via the dashboard (render.yaml is ready).
- One watch item: Render installs from `requirements.txt`; the pinned
  scikit-learn 1.9.1 must stay in sync with `model.pkl`. If the
  requirements are ever upgraded, retrain with `train_model.py` first.
