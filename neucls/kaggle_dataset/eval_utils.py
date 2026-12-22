"""Evaluation add-ons for NEU-CLS: Wilson CI, McNemar, robustness corruptions. numpy/scipy/PIL only."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import binomtest, norm
from sklearn.metrics import f1_score, recall_score

# One shared corruption table for all methods (kind, level). Fixed BEFORE running; report only, never tune on it.
ROBUSTNESS_GRID = (
    [("blur", s) for s in (1, 2, 3)]            # Gaussian blur sigma (pixels)
    + [("noise", s) for s in (5, 10, 20)]       # Gaussian noise sigma on the 0-255 scale
    + [("brightness", o) for o in (-40, -20, 20, 40)]  # additive offset on the 0-255 scale
    + [("contrast", a) for a in (0.5, 0.75)]    # (img-128)*alpha+128
)


def wilson_ci(k, n, alpha=0.05):
    """Wilson score interval for a proportion k/n (used for accuracy). Returns (lo, hi)."""
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    centre = (p + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return float(centre - half), float(centre + half)


def mcnemar_exact(y_true, pred_a, pred_b):
    """Exact two-sided McNemar. b = A right & B wrong, c = A wrong & B right; p from Binomial(b+c, 0.5)."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def corrupt(img_uint8, kind, level, seed):
    """Apply one corruption to a uint8 image; returns uint8 of the same shape. `seed` only matters for noise."""
    x = img_uint8.astype(np.float32)
    if kind == "blur":
        x = gaussian_filter(x, sigma=level)
    elif kind == "noise":
        x = x + np.random.default_rng(seed).normal(0.0, level, size=x.shape)
    elif kind == "brightness":
        x = x + level
    elif kind == "contrast":
        x = (x - 128.0) * level + 128.0
    else:
        raise ValueError(f"unknown corruption kind: {kind}")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def evaluate_robustness(predict_fn, test_images, y_true, seed=42):
    """Accuracy (+Wilson CI) on clean and corrupted test images. predict_fn: (N,200,200) uint8 -> (N,) int labels."""
    y_true = np.asarray(y_true)
    rows = []
    for kind, level in [("clean", 0)] + ROBUSTNESS_GRID:
        if kind == "clean":
            imgs = test_images
        else:  # per-image seed = seed + index, so noise is reproducible and identical across methods
            imgs = np.stack([corrupt(im, kind, level, seed + i) for i, im in enumerate(test_images)])
        k = int((np.asarray(predict_fn(imgs)) == y_true).sum())
        lo, hi = wilson_ci(k, len(y_true))
        rows.append({"kind": kind, "level": level, "accuracy": k / len(y_true), "ci_lo": lo, "ci_hi": hi, "n": len(y_true)})
    return pd.DataFrame(rows)


def summarize_test(y_true, y_pred, class_names):
    """Accuracy, Wilson 95% CI, macro-F1 and per-class recall (labels fixed to 0..K-1 so empty classes don't shift things)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    k, n = int((y_true == y_pred).sum()), len(y_true)
    lo, hi = wilson_ci(k, n)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": k / n, "correct": k, "n": n, "ci_lo": lo, "ci_hi": hi,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": {c: float(r) for c, r in zip(class_names, rec)},
    }


def mcnemar_vs_others(own_dir, results_root):
    """McNemar of own preds_test.csv vs every other <results_root>/*/preds_test.csv (same filenames required)."""
    own_dir = Path(own_dir)
    own = pd.read_csv(own_dir / "preds_test.csv").set_index("filename")
    rows = []
    for f in sorted(Path(results_root).glob("*/preds_test.csv")):
        if f.parent.resolve() == own_dir.resolve():
            continue
        other = pd.read_csv(f).set_index("filename")
        if set(other.index) != set(own.index):
            rows.append({"other": f.parent.name, "b": None, "c": None, "p_value": None, "note": "filename sets differ"})
            continue
        other = other.loc[own.index]
        rows.append({"other": f.parent.name, **mcnemar_exact(own["y_true"], own["y_pred"], other["y_pred"])})
    return pd.DataFrame(rows)


def plot_robustness(df, title, out_png):
    """One panel per corruption kind: accuracy vs level with Wilson CI; dashed line = clean accuracy."""
    import matplotlib
    import matplotlib.pyplot as plt
    clean = float(df.loc[df["kind"] == "clean", "accuracy"].iloc[0])
    kinds = [k for k in df["kind"].unique() if k != "clean"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 3.4), sharey=True)
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        d = df[df["kind"] == kind].sort_values("level")
        ax.errorbar(d["level"], d["accuracy"], yerr=[d["accuracy"] - d["ci_lo"], d["ci_hi"] - d["accuracy"]], marker="o", capsize=3)
        ax.axhline(clean, ls="--", color="gray")
        ax.set_title(kind); ax.set_xlabel("level"); ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("accuracy")
    fig.suptitle(title); fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
