"""Cotton leaf disease classifier — Flask app.

Upload a cotton leaf photo, get the predicted disease class with
per-class probabilities. Model: RandomForest (300 trees) on 227
handcrafted colour/texture/shape features. Held-out test accuracy 0.9191
(n=173), macro-F1 0.9203, 5-fold CV 0.9303 +/- 0.0257 (local run).
"""

import json
import os
import pickle

from flask import Flask, render_template, request

from features import extract_features_from_bytes

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "model.pkl")
SCALER_PATH = os.path.join(BASE, "scaler.pkl")
CLASSES_PATH = os.path.join(BASE, "classes.json")

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads

_model = None
_scaler = None
_classes = None


def get_model():
    global _model, _scaler, _classes
    if _model is None:
        with open(MODEL_PATH, "rb") as fh:
            _model = pickle.load(fh)
        with open(SCALER_PATH, "rb") as fh:
            _scaler = pickle.load(fh)
        with open(CLASSES_PATH) as fh:
            _classes = json.load(fh)["classes"]
    return _model, _scaler, _classes


@app.route("/health")
def health():
    return "ok", 200


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return render_template("index.html", error="Please choose an image file first.")
    f = request.files["image"]
    if f.filename == "":
        return render_template("index.html", error="Please choose an image file first.")
    try:
        data = f.read()
        feats = extract_features_from_bytes(data)
    except Exception:
        return render_template("index.html", error="That file could not be read as an image. Please upload a JPG or PNG leaf photo.")
    model, scaler, classes = get_model()
    x = scaler.transform([feats])
    probs = model.predict_proba(x)[0]
    order = sorted(range(len(classes)), key=lambda i: -probs[i])
    predicted = classes[order[0]]
    confidence = float(probs[order[0]])
    table = [{"name": classes[i], "prob": float(probs[i])} for i in order]
    return render_template("result.html", predicted=predicted,
                           confidence=confidence, table=table)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
