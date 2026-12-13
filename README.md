# Cotton Leaf Disease Classifier — Flask app

Upload a cotton leaf photo, get the predicted disease class with per-class
probabilities. The model is a RandomForest (300 trees) on 227 handcrafted
colour, texture and shape features.

## Model

- RandomForest, 300 trees, `class_weight=balanced_subsample`, seed 42
- Held-out test accuracy **0.9191** (n = 173), test macro-F1 **0.9203**
- 5-fold cross-validation (train only): **0.9303 ± 0.0257** (local run,
  scikit-learn 1.9.1; the published run scored CV 0.9328 with 1.6.1)
- Classes: Alternaria Leaf Spot, Bacterial Blight, Fusarium Wilt,
  Healthy Leaf, Verticillium Wilt
- The saved model (`model.pkl`, 4.7 MB) is shipped with the app — no
  training at startup. `train_model.py` retrains it from `features.csv`
  and `train_data.csv` is the compact training table (features + label +
  split) kept for reference.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Then open http://127.0.0.1:5000 and upload a leaf photo (JPG or PNG,
max 10 MB).

## Deploy on Render (free)

1. Push this folder to a new GitHub repo.
2. In the Render dashboard, create a New Web Service from that repo
   (the `render.yaml` in this folder sets it up: free plan, gunicorn).
3. The service builds with `pip install -r requirements.txt` and serves
   with `gunicorn app:app`. Health check: `/health`.

Note: the free tier has 512 MB RAM. The app runs a single gunicorn
worker; scikit-learn + scikit-image load at first prediction (lazy), so
the first request takes a few seconds while the model loads.

## Files

- `app.py` — Flask app (upload → predict)
- `features.py` — exact feature extraction from the original notebook
  (227 features, same order as `features.csv`)
- `train_model.py` — retrains the model from `features.csv`, saves
  `model.pkl` / `scaler.pkl` / `classes.json`
- `verify_features.py` — verifies `features.py` against `features.csv`
  using images pulled from the dataset zip
- `model.pkl`, `scaler.pkl`, `classes.json` — the saved model
- `train_data.csv`, `labels.csv` — training table and image inventory
  (build artifacts, not needed at runtime)
- `templates/`, `static/` — upload form, result page, CSS

## Please note

- The training labels are noisy: about 200 of the 1,149 clean training
  images carry an arbitrary alphabetically-first label (the same photo
  appears under two disease labels), so predictions carry that
  uncertainty.
- Weakest class: Bacterial Blight, recall 0.7241 on the held-out test
  set.
- This is a research demo, not a clinical or agronomic diagnostic.
  Photos in the training set come from a single site.

---

**Author:** Muhammad Zain Mushtaq — AI/ML Engineer & Data Scientist, Multan, Pakistan

**Portfolio:** [zainmushtaq9.github.io](https://zainmushtaq9.github.io/) · **LinkedIn:** [Muhammad Zain Mushtaq](https://www.linkedin.com/in/muhammad-zain-mushtaq-ab54871b2)

**Free tools:** [CreatorToolbox](https://zainmushtaq9.github.io/creator-toolbox/) — 60 free online tools for creators, no sign-up
