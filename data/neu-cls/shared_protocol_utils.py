"""Shared protocol utilities for NEU-CLS CS231 (LBP+KNN, Custom 4-Block CNN, ResNet-18)."""

from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASS_CODES: List[str] = ["Cr", "In", "Pa", "PS", "RS", "Sc"]
CLASS_TO_ID: Dict[str, int] = {c: i for i, c in enumerate(CLASS_CODES)}
CLASS_NAMES: Dict[str, str] = {
    "Cr": "Crazing",
    "In": "Inclusion",
    "Pa": "Patches",
    "PS": "Pitted Surface",
    "RS": "Rolled-in Scale",
    "Sc": "Scratches",
}


def _build_uniform_lbp_lut() -> np.ndarray:
    """Build 256->59 lookup table for 8-neighbor rotation-non-invariant Uniform LBP."""
    lut = np.full(256, 58, dtype=np.uint8)
    uniform_idx = 0
    for code in range(256):
        bits = [(code >> i) & 1 for i in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            lut[code] = uniform_idx
            uniform_idx += 1
    assert uniform_idx == 58
    return lut


_UNIFORM_LUT = _build_uniform_lbp_lut()

# Neighbor offsets in clockwise order around center pixel (R=1, P=8)
_NEIGHBOR_OFFSETS = [
    (-1, -1), (-1, 0), (-1, 1), (0, 1),
    (1, 1), (1, 0), (1, -1), (0, -1),
]


def load_gray_uint8(path: Path) -> np.ndarray:
    """Load an NEU-CLS .bmp image as uint8 grayscale (200, 200)."""
    arr = np.asarray(Image.open(path).convert("L"), dtype=np.uint8)
    assert arr.shape == (200, 200), f"Expected (200, 200), got {arr.shape} for {path}"
    assert arr.dtype == np.uint8, f"Expected uint8, got {arr.dtype} for {path}"
    return arr


def compute_uniform_lbp_map(img_u8: np.ndarray) -> np.ndarray:
    """Compute vectorized 8-neighbor R=1 Uniform LBP map (values 0..58)."""
    padded = np.pad(img_u8, pad_width=1, mode="edge")
    h, w = img_u8.shape
    center = padded[1 : 1 + h, 1 : 1 + w]
    code = np.zeros((h, w), dtype=np.uint8)
    for bit_idx, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
        nbr = padded[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
        code |= ((nbr >= center).astype(np.uint8) << bit_idx)
    return _UNIFORM_LUT[code]


def extract_global_lbp(img_u8: np.ndarray) -> np.ndarray:
    """Extract 59-dim L1-normalized global Uniform LBP histogram."""
    lbp_map = compute_uniform_lbp_map(img_u8)
    hist = np.bincount(lbp_map.ravel(), minlength=59).astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def extract_spatial_lbp(img_u8: np.ndarray, grid: Tuple[int, int] = (4, 4)) -> np.ndarray:
    """Extract spatial grid Uniform LBP histogram (default 4x4 -> 944 dims)."""
    lbp_map = compute_uniform_lbp_map(img_u8)
    gh, gw = grid
    h, w = lbp_map.shape
    ch, cw = h // gh, w // gw
    feats = []
    for r in range(gh):
        for c in range(gw):
            patch = lbp_map[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            hist = np.bincount(patch.ravel(), minlength=59).astype(np.float32)
            feats.append(hist / (hist.sum() + 1e-8))
    return np.concatenate(feats, axis=0)


def extract_gray_hist(img_u8: np.ndarray, bins: int = 32) -> np.ndarray:
    """Extract L1-normalized grayscale intensity histogram."""
    hist, _ = np.histogram(img_u8, bins=bins, range=(0, 256))
    hist = hist.astype(np.float32)
    return hist / (hist.sum() + 1e-8)


def compute_train_mean_std(splits_df: pd.DataFrame, img_dir: Path) -> Tuple[float, float]:
    """Compute pixel mean and std on [0, 1] scale using ONLY split == 'train'."""
    train_df = splits_df[splits_df["split"] == "train"]
    if train_df.empty:
        raise ValueError("Training split is empty.")
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    total_pixels = 0
    for fname in train_df["filename"]:
        arr = load_gray_uint8(img_dir / fname).astype(np.float64) / 255.0
        pixel_sum += arr.sum()
        pixel_sq_sum += np.square(arr).sum()
        total_pixels += arr.size
    mean = pixel_sum / total_pixels
    std = float(np.sqrt(pixel_sq_sum / total_pixels - mean ** 2))
    return float(mean), std


def save_predictions(
    out_csv: Path,
    filenames: List[str],
    y_true: np.ndarray,
    probs: np.ndarray,
) -> pd.DataFrame:
    """Save standardized predictions CSV (filename, y_true, y_pred, prob_0..prob_5)."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=int)
    assert probs.shape == (len(filenames), 6), f"Unexpected probs shape: {probs.shape}"
    y_pred = np.argmax(probs, axis=1)

    data = {
        "filename": list(filenames),
        "y_true": y_true,
        "y_pred": y_pred,
    }
    for i in range(6):
        data[f"prob_{i}"] = probs[:, i]

    df = pd.DataFrame(data)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
    """Compute simplified CS231 evaluation metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    acc = float(accuracy_score(y_true, y_pred))
    correct = int((y_true == y_pred).sum())
    total = int(len(y_true))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))
    report = classification_report(
        y_true, y_pred, labels=list(range(6)), target_names=CLASS_CODES, output_dict=True, zero_division=0
    )
    return {
        "accuracy": acc,
        "correct": correct,
        "total": total,
        "macro_precision": float(prec),
        "macro_recall": float(rec),
        "macro_f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "per_class": {c: report[c] for c in CLASS_CODES},
    }
