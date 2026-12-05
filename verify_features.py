"""Verify features.py against features.csv using images pulled from the zip.

Picks one test-split image per class, pulls it out of the dataset zip
with `unzip -p` (never extracts the whole zip), extracts features with
features.py, compares them to the matching row in features.csv, and
checks the saved model predicts the true label.
"""

import os
import subprocess

import numpy as np
import pandas as pd

WORK = os.environ.get("COTTON_WORK_DIR", "")
if not WORK:
    raise SystemExit("set COTTON_WORK_DIR to the topic-63 work folder before running")
APP = os.path.dirname(os.path.abspath(__file__))
ZIP = os.path.join(WORK, "cotton-leaf-diseases-dataset.zip")

import pickle  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, APP)
from features import extract_features_from_bytes  # noqa: E402


def main():
    labels = pd.read_csv(os.path.join(APP, "labels.csv"))
    train_data = pd.read_csv(os.path.join(APP, "train_data.csv"), usecols=["label", "split"])
    labels["split"] = train_data["split"].values
    labels["label"] = train_data["label"].values
    feats = pd.read_csv(os.path.join(WORK, "features.csv"))
    feat_cols = [c for c in feats.columns if c.startswith("f")]
    with open(os.path.join(APP, "model.pkl"), "rb") as fh:
        model = pickle.load(fh)
    with open(os.path.join(APP, "scaler.pkl"), "rb") as fh:
        scaler = pickle.load(fh)
    classes = ["Alternaria Leaf Spot", "Bacterial Blight", "Fusarium Wilt",
               "Healthy Leaf", "Verticillium Wilt"]
    test = labels[labels["split"] == "test"]
    picked = test.groupby("class").first().reset_index()
    print("verification images:", len(picked))
    worst_max = 0.0
    correct = 0
    for _, r in picked.iterrows():
        rel = os.path.relpath(r["path"], WORK)
        data = subprocess.run(["unzip", "-p", ZIP, rel],
                              capture_output=True, check=True).stdout
        got = np.array(extract_features_from_bytes(data), dtype=np.float64)
        ref = feats.loc[int(r["row"]), feat_cols].values.astype(np.float64)
        max_diff = float(np.max(np.abs(got - ref)))
        mean_diff = float(np.mean(np.abs(got - ref)))
        worst_max = max(worst_max, max_diff)
        pred = classes[int(model.predict(scaler.transform(got.reshape(1, -1)))[0])]
        ok = pred == r["class"]
        correct += int(ok)
        print(f"{r['class']}: max_diff={max_diff:.2e} mean_diff={mean_diff:.2e} "
              f"predicted={pred} true={r['class']} match={ok}")
    print(f"worst max abs diff across {len(picked)} images: {worst_max:.2e}")
    print(f"model predictions correct: {correct}/{len(picked)}")
    assert worst_max < 1e-9, "feature mismatch vs features.csv"
    assert correct == len(picked), "model mispredicted a verification image"


if __name__ == "__main__":
    main()
