"""Retrain the cotton leaf RandomForest from features.csv and save it.

Rebuilds the exact clean inventory + stratified split from the original
notebook (seed 42), so the retrained model is the same model that scored
test accuracy 0.9191 on the published run. Run: python train_model.py
"""

import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

WORK = os.environ.get("COTTON_WORK_DIR", "")
if not WORK:
    raise SystemExit("set COTTON_WORK_DIR to the topic-63 work folder before running")
APP = os.path.dirname(os.path.abspath(__file__))
ROOT = glob.glob(os.path.join(WORK, "Cotton Leaf Image Dataset for Disease Classificati*"))[0]
ORIG_DIR = os.path.join(ROOT, "Cotton_Original_Dataset")

CLASSES = ["Alternaria Leaf Spot", "Bacterial Blight", "Fusarium Wilt",
           "Healthy Leaf", "Verticillium Wilt"]


def list_images(folder):
    out = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG"):
        out.extend(glob.glob(os.path.join(folder, "**", ext), recursive=True))
    return sorted(set(out))


def parse_path(path, base):
    rel = os.path.relpath(path, base)
    parts = rel.split(os.sep)[:-1]
    split_words = {"train", "test", "val", "valid", "validation", "training", "testing"}
    cls_parts = [p for p in parts if p.lower() not in split_words]
    return cls_parts[-1] if cls_parts else "unknown"


def md5_of(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_clean_df():
    orig_files = list_images(ORIG_DIR)
    orig_rows = [(f, parse_path(f, ORIG_DIR)) for f in orig_files]
    orig_df = pd.DataFrame(orig_rows, columns=["path", "class"])
    hashes = {}
    for p in orig_files:
        hashes.setdefault(md5_of(p), []).append(p)
    dups = {k: v for k, v in hashes.items() if len(v) > 1}
    keep_mask = np.ones(len(orig_df), dtype=bool)
    for v in dups.values():
        for p in v[1:]:
            keep_mask &= (orig_df["path"] != p).values
    clean_df = orig_df[keep_mask].reset_index(drop=True)
    return clean_df


def main():
    clean_df = build_clean_df()
    print("clean images:", len(clean_df))
    inventory_key = hashlib.md5("\n".join(sorted(clean_df["path"].tolist())).encode()).hexdigest()
    feats = pd.read_csv(os.path.join(WORK, "features.csv"))
    feat_cols = [c for c in feats.columns if c.startswith("f")]
    print("feature columns:", len(feat_cols), "rows:", len(feats))
    assert len(feat_cols) == 227, "expected 227 features"
    assert len(feats) == len(clean_df), "features rows != clean images"
    assert bool((feats["inventory_key"] == inventory_key).all()), "inventory_key mismatch"
    print("inventory_key verified:", inventory_key)
    X_all = feats[feat_cols].values.astype(np.float64)
    print("NaN values:", int(np.isnan(X_all).sum()))
    const_cols = np.where(X_all.std(axis=0) == 0)[0]
    print("constant feature columns:", len(const_cols))
    assert len(const_cols) == 0, "unexpected constant columns"

    from sklearn.model_selection import train_test_split
    train_df, temp_df = train_test_split(clean_df, test_size=0.30,
                                         stratify=clean_df["class"], random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.50,
                                       stratify=temp_df["class"], random_state=42)
    path_index = {p: i for i, p in enumerate(clean_df["path"])}
    tr_idx = np.array([path_index[p] for p in train_df["path"]])
    va_idx = np.array([path_index[p] for p in val_df["path"]])
    te_idx = np.array([path_index[p] for p in test_df["path"]])
    y_all = clean_df["class"].values
    y_codes = {c: i for i, c in enumerate(CLASSES)}
    X_train, y_train = X_all[tr_idx], np.array([y_codes[v] for v in y_all[tr_idx]])
    X_val, y_val = X_all[va_idx], np.array([y_codes[v] for v in y_all[va_idx]])
    X_test, y_test = X_all[te_idx], np.array([y_codes[v] for v in y_all[te_idx]])
    print("train:", X_train.shape, "val:", X_val.shape, "test:", X_test.shape)

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    model = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                   n_jobs=-1, random_state=42)
    model.fit(X_train_s, y_train)
    test_pred = model.predict(X_test_s)
    test_acc = accuracy_score(y_test, test_pred)
    test_f1 = f1_score(y_test, test_pred, average="macro")
    print("test accuracy:", round(float(test_acc), 4))
    print("test macro F1:", round(float(test_f1), 4))
    print("train accuracy:", round(float(accuracy_score(y_train, model.predict(X_train_s))), 4))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = cross_val_score(model, X_train_s, y_train, cv=skf, scoring="accuracy")
    print("CV folds:", [round(float(v), 4) for v in cv])
    print("CV mean:", round(float(cv.mean()), 4), "+/-", round(float(cv.std()), 4))
    print(classification_report(y_test, test_pred, target_names=CLASSES))

    import pickle
    with open(os.path.join(APP, "model.pkl"), "wb") as fh:
        pickle.dump(model, fh)
    with open(os.path.join(APP, "scaler.pkl"), "wb") as fh:
        pickle.dump(scaler, fh)
    with open(os.path.join(APP, "classes.json"), "w") as fh:
        json.dump({"classes": CLASSES}, fh)
    # Compact training table (features + label + split) for train-at-startup.
    split_of = {}
    for p in train_df["path"]:
        split_of[p] = "train"
    for p in val_df["path"]:
        split_of[p] = "val"
    for p in test_df["path"]:
        split_of[p] = "test"
    train_data = pd.DataFrame(X_all, columns=feat_cols)
    train_data["label"] = y_all
    train_data["split"] = [split_of[p] for p in clean_df["path"]]
    train_data.to_csv(os.path.join(APP, "train_data.csv"), index=False)
    labels = clean_df.copy()
    labels["row"] = range(len(clean_df))
    labels.to_csv(os.path.join(APP, "labels.csv"), index=False)
    for name in ("model.pkl", "scaler.pkl", "classes.json", "train_data.csv", "labels.csv"):
        p = os.path.join(APP, name)
        print(name, os.path.getsize(p), "bytes")


if __name__ == "__main__":
    main()
