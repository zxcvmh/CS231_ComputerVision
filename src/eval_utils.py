"""Hàm tính khoảng tin cậy Wilson, kiểm định Exact McNemar và đánh giá độ bền nhiễu Robustness."""

from pathlib import Path
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.stats import binomtest, norm
from sklearn.metrics import f1_score, recall_score

# Lưới 12 mức suy giảm ảnh cố định dùng chung để đối chứng giữa các phương pháp.
ROBUSTNESS_GRID: List[Tuple[str, float]] = (
    [("blur", s) for s in (1, 2, 3)]
    + [("noise", s) for s in (5, 10, 20)]
    + [("brightness", o) for o in (-40, -20, 20, 40)]
    + [("contrast", a) for a in (0.5, 0.75)]
)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    """Tính khoảng tin cậy Wilson 95% cho tỷ lệ phân loại đúng k/n."""
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return float(centre - half), float(centre + half)


def mcnemar_exact(y_true, pred_a, pred_b) -> Dict[str, float]:
    """Kiểm định Exact McNemar hai phía: b = A đúng & B sai, c = A sai & B đúng."""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    p = 1.0 if b + c == 0 else float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {"b": b, "c": c, "p_value": p}


def corrupt(img_uint8: np.ndarray, kind: str, level: float, seed: int) -> np.ndarray:
    """Áp dụng một phép làm nhiễu lên ảnh xám uint8 gốc trước khi trích đặc trưng."""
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
        raise ValueError(f"Loại nhiễu không hợp lệ: {kind}")
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def evaluate_robustness(
    predict_fn: Callable[[np.ndarray], np.ndarray],
    test_images: np.ndarray,
    y_true: np.ndarray,
    seed: int = 42,
) -> pd.DataFrame:
    """Đánh giá độ chính xác (kèm Wilson CI) trên ảnh sạch và đủ 12 mức nhiễu theo hạt giống seed + i."""
    y_true = np.asarray(y_true)
    rows = []
    for kind, level in [("clean", 0)] + ROBUSTNESS_GRID:
        if kind == "clean":
            imgs = test_images
        else:
            # Cố định hạt giống theo chỉ số ảnh để các mô hình nhận cùng một bản nhiễu.
            imgs = np.stack([corrupt(im, kind, level, seed + i) for i, im in enumerate(test_images)])
        k = int((np.asarray(predict_fn(imgs)) == y_true).sum())
        lo, hi = wilson_ci(k, len(y_true))
        rows.append({
            "kind": kind,
            "level": level,
            "accuracy": k / len(y_true),
            "ci_lo": lo,
            "ci_hi": hi,
            "n": len(y_true),
        })
    return pd.DataFrame(rows)


def summarize_test(y_true, y_pred, class_names: Sequence[str]) -> Dict:
    """Tổng hợp Accuracy, Wilson CI, Macro-F1 và Recall từng lớp theo đúng thứ tự nhãn cố định."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = list(range(len(class_names)))
    k, n = int((y_true == y_pred).sum()), len(y_true)
    lo, hi = wilson_ci(k, n)
    rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": k / n,
        "correct": k,
        "n": n,
        "ci_lo": lo,
        "ci_hi": hi,
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)),
        "per_class_recall": {c: float(r) for c, r in zip(class_names, rec)},
    }


def mcnemar_vs_others(own_dir: Path, results_root: Path) -> pd.DataFrame:
    """Chạy kiểm định Exact McNemar giữa kết quả hiện tại với các phương pháp khác trong thư mục results."""
    own_dir = Path(own_dir)
    own = pd.read_csv(own_dir / "preds_test.csv").set_index("filename")
    rows = []
    for f in sorted(Path(results_root).glob("*/preds_test.csv")):
        if f.parent.resolve() == own_dir.resolve():
            continue
        other = pd.read_csv(f).set_index("filename")
        if set(other.index) != set(own.index):
            rows.append({"other": f.parent.name, "b": None, "c": None, "p_value": None, "note": "Khác tập ảnh"})
            continue
        other = other.loc[own.index]
        rows.append({"other": f.parent.name, **mcnemar_exact(own["y_true"], own["y_pred"], other["y_pred"])})
    return pd.DataFrame(rows)


def plot_robustness(df: pd.DataFrame, title: str, out_png: Path) -> None:
    """Vẽ biểu đồ độ chính xác theo từng loại và mức nhiễu kèm thanh sai số Wilson CI."""
    import matplotlib.pyplot as plt

    clean = float(df.loc[df["kind"] == "clean", "accuracy"].iloc[0])
    kinds = [k for k in df["kind"].unique() if k != "clean"]
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.6 * len(kinds), 3.4), sharey=True)
    for ax, kind in zip(np.atleast_1d(axes), kinds):
        d = df[df["kind"] == kind].sort_values("level")
        ax.errorbar(
            d["level"],
            d["accuracy"],
            yerr=[d["accuracy"] - d["ci_lo"], d["ci_hi"] - d["accuracy"]],
            marker="o",
            capsize=3,
        )
        ax.axhline(clean, ls="--", color="gray")
        ax.set_title(kind)
        ax.set_xlabel("level")
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("accuracy")
    fig.suptitle(title)
    fig.tight_layout()
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
