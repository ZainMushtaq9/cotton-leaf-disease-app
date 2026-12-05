"""Feature extraction for the cotton leaf disease model.

Exact copy of the extraction code from the original notebook
(63-cotton-leaf-disease-original.ipynb): 227 handcrafted colour, texture
and shape features per image, in the same order as features.csv:
colour 18 (RGB/HSV/LAB means + stds) + histograms 48 (16 bins per RGB
channel) + leaf fractions 3 (green / yellow / brown) + LBP 10 + HOG 144
+ edge / sharpness / brightness / contrast 4 = 227.
"""

import io

import numpy as np
from PIL import Image
from skimage import color as skcolor
from skimage import filters
from skimage.feature import hog, local_binary_pattern


def extract_features_from_array(img):
    """img: float64 RGB array in [0, 1], already resized to 128x128."""
    rgb = img
    hsv = skcolor.rgb2hsv(rgb)
    lab = skcolor.rgb2lab(rgb)
    gray = skcolor.rgb2gray(rgb)
    feats = []
    for ch in range(3):
        feats.append(float(rgb[:, :, ch].mean()))
        feats.append(float(rgb[:, :, ch].std()))
    for ch in range(3):
        feats.append(float(hsv[:, :, ch].mean()))
        feats.append(float(hsv[:, :, ch].std()))
    for ch in range(3):
        feats.append(float(lab[:, :, ch].mean()))
        feats.append(float(lab[:, :, ch].std()))
    for ch in range(3):
        hist, _ = np.histogram(rgb[:, :, ch], bins=16, range=(0, 1), density=True)
        feats.extend([float(v) for v in hist])
    h = hsv[:, :, 0]
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    feats.append(float(np.mean((h >= 0.10) & (h <= 0.42) & (s > 0.15))))
    feats.append(float(np.mean((h >= 0.06) & (h < 0.14) & (s > 0.15))))
    feats.append(float(np.mean((h >= 0.04) & (h < 0.13) & (s > 0.20) & (v < 0.55))))
    lbp = local_binary_pattern(gray, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, 11), range=(0, 10), density=True)
    feats.extend([float(x) for x in hist])
    fd = hog(gray, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(1, 1), feature_vector=True)
    feats.extend([float(x) for x in fd])
    edges = filters.sobel(gray)
    feats.append(float((edges > 0.1).mean()))
    feats.append(float(np.abs(np.gradient(np.gradient(gray, axis=0), axis=0)).mean()))
    feats.append(float(v.mean()))
    feats.append(float(np.std(v, axis=(0, 1))))
    return feats


def extract_features(path):
    with Image.open(path) as im:
        img = np.asarray(im.convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.float64)
    return extract_features_from_array(img / 255.0)


def extract_features_from_bytes(data):
    with Image.open(io.BytesIO(data)) as im:
        img = np.asarray(im.convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.float64)
    return extract_features_from_array(img / 255.0)
