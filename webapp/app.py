"""Streamlit demo: classify one steel-surface image (NEU-CLS, 6 classes) with 3 methods side by side."""

import sys
import time
from pathlib import Path

import joblib
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from scipy.ndimage import sobel
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parent.parent
NEUCLS_ROOT = REPO_ROOT / "neucls"
RESULTS = NEUCLS_ROOT / "results"
KAGGLE_DIR = NEUCLS_ROOT / "kaggle_dataset"
DATA_DIR = REPO_ROOT / "data" / "neu-cls" / "NEU-CLS"

if str(KAGGLE_DIR) not in sys.path:
    sys.path.insert(0, str(KAGGLE_DIR))

from shared_protocol_utils import (
    CLASS_CODES,
    CLASS_NAMES,
    compute_uniform_lbp_map,
    extract_spatial_lbp,
)


def _apply_colormap(norm_2d: np.ndarray, cmap_name: str) -> np.ndarray:
    rgba = matplotlib.colormaps[cmap_name](np.clip(norm_2d, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def _draw_grid_overlay(rgb: np.ndarray, grid: tuple[int, int]) -> np.ndarray:
    out = rgb.copy()
    gh, gw = grid
    h, w = out.shape[:2]
    for r in range(1, gh):
        y = (r * h) // gh
        out[max(0, y - 1) : min(h, y + 1), :] = 240
    for c in range(1, gw):
        x = (c * w) // gw
        out[:, max(0, x - 1) : min(w, x + 1)] = 240
    return out


def preprocess_image(source):
    """Convert an uploaded file or image path to 200x200 uint8 grayscale per PROTOCOL.md."""
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Không thể đọc file ảnh hợp lệ: {exc}") from exc

    orig_size = img.size
    orig_mode = img.mode
    gray = img.convert("L")
    resized = gray.size != (200, 200)
    if resized:
        gray = gray.resize((200, 200), Image.Resampling.BILINEAR)
    return np.asarray(gray, dtype=np.uint8), {
        "orig_size": orig_size,
        "orig_mode": orig_mode,
        "resized": resized,
    }


@st.cache_data
def load_test_samples() -> dict[str, list[str]]:
    splits_path = KAGGLE_DIR / "splits.csv"
    if not splits_path.exists() or not DATA_DIR.exists():
        return {}
    df = pd.read_csv(splits_path)
    test_df = df[df["split"] == "test"]
    samples: dict[str, list[str]] = {}
    for code in CLASS_CODES:
        files = sorted(
            fname
            for fname in test_df.loc[test_df["class_code"] == code, "filename"].tolist()
            if (DATA_DIR / fname).exists()
        )
        if files:
            samples[code] = files
    return samples


def compute_sobel_features(img_u8: np.ndarray, n_bins: int = 18) -> tuple[np.ndarray, np.ndarray]:
    """Compute 3x3 Sobel gradient magnitude map and L1-normalized orientation energy histogram (0..180 deg)."""
    img_f = img_u8.astype(np.float32)
    gx = sobel(img_f, axis=1)
    gy = sobel(img_f, axis=0)
    mag = np.hypot(gx, gy)
    angle = np.degrees(np.arctan2(gy, gx)) % 180.0
    hist, _ = np.histogram(angle, bins=n_bins, range=(0.0, 180.0), weights=mag)
    hist = hist.astype(np.float64)
    hist /= hist.sum() + 1e-8
    return mag, hist


def compute_glcm_summary(
    img_u8: np.ndarray,
    levels: int = 16,
    distances: tuple[int, ...] = (1, 2, 4),
    angles_deg: tuple[int, ...] = (0, 45, 90, 135),
) -> tuple[np.ndarray, dict[str, float]]:
    """Pure-NumPy symmetric normalized GLCM producing mean/range of 4 Haralick statistics."""
    q = (img_u8.astype(np.int32) * levels) // 256
    i_grid, j_grid = np.indices((levels, levels), dtype=np.float64)
    diff_abs = np.abs(i_grid - j_grid)
    diff_sq = (i_grid - j_grid) ** 2

    vals: dict[str, list[float]] = {
        "Contrast": [],
        "Homogeneity": [],
        "Energy": [],
        "Correlation": [],
    }

    for d in distances:
        for deg in angles_deg:
            if deg == 0:
                a, b = q[:, :-d], q[:, d:]
            elif deg == 45:
                a, b = q[d:, :-d], q[:-d, d:]
            elif deg == 90:
                a, b = q[d:, :], q[:-d, :]
            else:
                a, b = q[d:, d:], q[:-d, :-d]

            flat = a.ravel() * levels + b.ravel()
            p = np.bincount(flat, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            p = p + p.T
            p /= p.sum() + 1e-12

            contrast = float(np.sum(diff_sq * p))
            homogeneity = float(np.sum(p / (1.0 + diff_abs)))
            energy = float(np.sqrt(np.sum(p * p)))

            mu_i = float(np.sum(i_grid * p))
            mu_j = float(np.sum(j_grid * p))
            std_i = float(np.sqrt(np.sum(((i_grid - mu_i) ** 2) * p)))
            std_j = float(np.sqrt(np.sum(((j_grid - mu_j) ** 2) * p)))
            correlation = float(np.sum((i_grid - mu_i) * (j_grid - mu_j) * p) / (std_i * std_j + 1e-8))

            vals["Contrast"].append(contrast)
            vals["Homogeneity"].append(homogeneity)
            vals["Energy"].append(energy)
            vals["Correlation"].append(correlation)

    feat_parts = []
    stats_mean = {}
    for key in ("Contrast", "Homogeneity", "Energy", "Correlation"):
        arr = np.asarray(vals[key], dtype=np.float64)
        mean_val = float(arr.mean())
        range_val = float(arr.max() - arr.min())
        feat_parts.extend([mean_val, range_val])
        stats_mean[key] = mean_val

    return np.asarray(feat_parts, dtype=np.float64), stats_mean


def _build_glcm_sobel_viz(img: np.ndarray, sobel_bins: int = 18) -> dict:
    mag, orient_hist = compute_sobel_features(img, n_bins=sobel_bins)
    mag_norm = mag / (np.percentile(mag, 99.5) + 1e-8)
    sobel_rgb = _apply_colormap(mag_norm, "inferno")
    _, glcm_stats = compute_glcm_summary(img)
    bin_step = 180 // sobel_bins
    orient_series = pd.Series(
        orient_hist,
        index=[f"{i * bin_step:03d}°" for i in range(sobel_bins)],
    )
    return {
        "viz_items": [{"image": sobel_rgb, "caption": "Bản đồ biên độ cạnh Sobel |∇I|"}],
        "extra_chart": orient_series,
        "extra_chart_caption": "Histogram năng lượng hướng cạnh Sobel (0°–180°)",
        "extra_stats": glcm_stats,
    }


def _check_and_load_torch_ckpt(subdir: str, fname: str):
    """Check checkpoint existence before importing torch so status messages reflect the real cause."""
    ckpt_path = RESULTS / subdir / fname
    if not ckpt_path.exists():
        return None, f"Chưa có file trọng số (`neucls/results/{subdir}/{fname}`)."
    try:
        import torch
    except ImportError as exc:
        return (
            None,
            f"Chưa cài đặt thư viện `{exc.name}` trong môi trường hiện tại (cài `torch` để chạy mô hình này).",
        )

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return None, f"Không thể đọc checkpoint `{fname}`: {type(exc).__name__}: {exc}"

    return {"torch": torch, "ckpt": ckpt}, None


def _find_first_existing(subdir: str, names: tuple[str, ...]) -> Path | None:
    for fname in names:
        candidate = RESULTS / subdir / fname
        if candidate.exists():
            return candidate
    return None


def load_lbp_svm():
    ckpt_path = _find_first_existing("pp5_lbp_svm", ("lbp_svm_model.joblib", "lbp_svm_model.pkl"))
    if ckpt_path is not None:
        try:
            bundle = joblib.load(ckpt_path)
            if isinstance(bundle, dict):
                clf = bundle.get("model") or bundle.get("clf")
                if clf is None:
                    raise ValueError("Bundle thiếu khóa 'model' hoặc 'clf'.")
                if "grid" in bundle:
                    grid = tuple(bundle["grid"])
                else:
                    g = int(bundle.get("g", 2))
                    grid = (g, g)
                use_sqrt = bool(bundle.get("use_sqrt", True))
                scaler = bundle.get("scaler")
                meta = str(bundle.get("meta", f"g={grid[0]}x{grid[1]}, RBF-Hellinger"))
            else:
                clf = bundle
                grid = (2, 2)
                use_sqrt = True
                scaler = None
                meta = "g=2x2, RBF-Hellinger"
            return {
                "clf": clf,
                "grid": grid,
                "use_sqrt": use_sqrt,
                "scaler": scaler,
                "is_fallback": False,
                "meta": meta,
            }, None
        except Exception as exc:
            return None, f"Lỗi khi nạp checkpoint `{ckpt_path.name}`: {type(exc).__name__}: {exc}"

    # Fast local fallback: pool existing 4x4 LBP histograms to exact 2x2 and fit RBF-Hellinger SVM (~1s)
    npz_path = RESULTS / "pp1_lbp_knn" / "lbp_knn_model.npz"
    if not npz_path.exists():
        return None, "Chưa có file trọng số (`neucls/results/pp5_lbp_svm/lbp_svm_model.joblib`)."
    try:
        d = np.load(npz_path, allow_pickle=False)
        x_4x4 = d["X_train"].astype(np.float64).reshape(-1, 4, 4, 59)
        x_2x2 = x_4x4.reshape(-1, 2, 2, 2, 2, 59).mean(axis=(2, 4)).reshape(-1, 236)
        x_sqrt = np.sqrt(np.maximum(x_2x2, 0.0))
        y_train = d["y_train"].astype(int)
        clf = CalibratedClassifierCV(
            SVC(C=10.0, kernel="rbf", gamma=24.0, random_state=42),
            cv=5,
            ensemble=False,
        ).fit(x_sqrt, y_train)
        return {
            "clf": clf,
            "grid": (2, 2),
            "use_sqrt": True,
            "scaler": None,
            "is_fallback": True,
            "meta": "g=2x2, RBF-Hellinger, C=10, γ=24",
        }, None
    except Exception as exc:
        return None, f"Lỗi khi khởi tạo model LBP + SVM: {type(exc).__name__}: {exc}"


def predict_lbp_svm(m, img: np.ndarray, with_viz: bool = True) -> dict:
    t0 = time.perf_counter()
    feat = extract_spatial_lbp(img, grid=m["grid"]).astype(np.float64)
    if m["use_sqrt"]:
        feat = np.sqrt(np.maximum(feat, 0.0))
    x = feat.reshape(1, -1)
    if m["scaler"] is not None:
        x = m["scaler"].transform(x)
    pred_id = int(m["clf"].predict(x)[0])
    probs = m["clf"].predict_proba(x)[0] if hasattr(m["clf"], "predict_proba") else None
    ms = (time.perf_counter() - t0) * 1000.0

    viz_items = []
    if with_viz:
        lbp_map = compute_uniform_lbp_map(img)
        lbp_rgb = _apply_colormap(lbp_map.astype(np.float32) / 58.0, "magma")
        lbp_grid_rgb = _draw_grid_overlay(lbp_rgb, m["grid"])
        viz_items.append(
            {
                "image": lbp_grid_rgb,
                "caption": f"Bản đồ Uniform LBP + lưới {m['grid'][0]}x{m['grid'][1]} (59 bins/ô)",
            }
        )

    fallback_note = (
        "Đang dùng model fit tạm theo cấu hình slide (g=2, C=10, γ=24). "
        "Đặt `lbp_svm_model.joblib` vào `neucls/results/pp5_lbp_svm/` để dùng checkpoint chính thức của TV1."
        if m["is_fallback"]
        else None
    )

    return {
        "label_id": pred_id,
        "probs": probs,
        "ms": ms,
        "meta": m["meta"],
        "viz_items": viz_items,
        "fallback_note": fallback_note,
    }


def load_cnn():
    loaded, err = _check_and_load_torch_ckpt("pp2_custom_cnn", "custom_cnn_best.pth")
    if err is not None:
        return None, err

    torch = loaded["torch"]
    ck = loaded["ckpt"]
    nn = torch.nn

    class Custom4BlockCNN(nn.Module):
        """Matches neucls/notebooks/cnn_4block_neu_cls.ipynb submodule names for state_dict compatibility."""

        def __init__(self, num_classes: int = 6, in_channels: int = 1, use_bn: bool = True, dropout: float = 0.4):
            super().__init__()

            def make_block(ic: int, oc: int):
                layers = [nn.Conv2d(ic, oc, kernel_size=3, padding=1)]
                if use_bn:
                    layers.append(nn.BatchNorm2d(oc))
                layers.extend([nn.ReLU(inplace=True), nn.MaxPool2d(2)])
                return nn.Sequential(*layers)

            self.block1 = make_block(in_channels, 16)
            self.block2 = make_block(16, 32)
            self.block3 = make_block(32, 64)
            self.block4 = make_block(64, 128)
            self.pool = nn.AdaptiveAvgPool2d((4, 4))
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(dropout),
                nn.Linear(128 * 4 * 4, 128),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(128, num_classes),
            )

        def forward(self, x):
            return self.classifier(self.pool(self.block4(self.block3(self.block2(self.block1(x))))))

    try:
        net = Custom4BlockCNN(
            num_classes=len(CLASS_CODES),
            in_channels=int(ck.get("in_channels", 1)),
            use_bn=bool(ck.get("use_bn", True)),
            dropout=float(ck.get("dropout", 0.4)),
        )
        net.load_state_dict(ck["state_dict"])
        mean = float(ck["train_mean"])
        std = float(ck["train_std"])
    except Exception as exc:
        return None, f"Lỗi nạp trọng số CNN: {type(exc).__name__}: {exc}"

    return {"torch": torch, "net": net.eval(), "mean": mean, "std": std}, None


def predict_cnn(m, img: np.ndarray, with_viz: bool = True) -> dict:
    t = m["torch"]
    x = (t.from_numpy(img.astype(np.float32))[None, None] / 255.0 - m["mean"]) / m["std"]
    t0 = time.perf_counter()
    with t.no_grad():
        probs = t.softmax(m["net"](x), dim=1)[0].numpy()
    ms = (time.perf_counter() - t0) * 1000.0
    pred_id = int(probs.argmax())

    viz_items = []
    if with_viz:
        with t.no_grad():
            fmap = m["net"].block1(x)[0].mean(dim=0).numpy()
        fmap_norm = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
        viz_items.append(
            {
                "image": _apply_colormap(fmap_norm, "viridis"),
                "caption": "Block 1 Feature Map (TB 16 kênh)",
            }
        )

        acts, grads = [], []
        h_fwd = m["net"].block4.register_forward_hook(lambda _mod, _inp, out: acts.append(out.detach()))
        h_bwd = m["net"].block4.register_full_backward_hook(lambda _mod, _gi, go: grads.append(go[0].detach()))
        try:
            logits = m["net"](x)
            m["net"].zero_grad(set_to_none=True)
            logits[0, pred_id].backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()

        weights = grads[0].mean(dim=(2, 3), keepdim=True)
        cam = t.relu((weights * acts[0]).sum(dim=1)).squeeze().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_200 = (
            np.asarray(
                Image.fromarray((cam * 255).astype(np.uint8)).resize((200, 200), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
            / 255.0
        )
        heat_rgb = _apply_colormap(cam_200, "jet").astype(np.float32)
        base_rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        gradcam_rgb = np.clip(0.58 * base_rgb + 0.42 * heat_rgb, 0, 255).astype(np.uint8)
        viz_items.append({"image": gradcam_rgb, "caption": "Grad-CAM (Block 4)"})

    return {
        "label_id": pred_id,
        "probs": probs,
        "ms": ms,
        "meta": "Grayscale 200x200, 360.678 params",
        "viz_items": viz_items,
    }


def load_glcm_sobel_logreg():
    ckpt_path = _find_first_existing(
        "pp3_glcm_sobel_logreg",
        ("glcm_sobel_logreg.joblib", "glcm_sobel_logreg.pkl"),
    )
    if ckpt_path is None:
        return None, "Chưa có file trọng số (`neucls/results/pp3_glcm_sobel_logreg/glcm_sobel_logreg.joblib`)."

    try:
        bundle = joblib.load(ckpt_path)
        if isinstance(bundle, dict):
            clf = bundle.get("model") or bundle.get("clf")
            if clf is None:
                raise ValueError("Bundle thiếu khóa 'model' hoặc 'clf'.")
            return {
                "clf": clf,
                "scaler": bundle.get("scaler"),
                "extract_fn": bundle.get("extract_fn"),
                "glcm_levels": int(bundle.get("glcm_levels", 16)),
                "glcm_distances": tuple(bundle.get("glcm_distances", (1, 2, 4))),
                "glcm_angles": tuple(bundle.get("glcm_angles", (0, 45, 90, 135))),
                "sobel_bins": int(bundle.get("sobel_bins", 18)),
                "meta": str(bundle.get("meta", "GLCM + Sobel + Softmax LogReg")),
            }, None
        return {
            "clf": bundle,
            "scaler": None,
            "extract_fn": None,
            "glcm_levels": 16,
            "glcm_distances": (1, 2, 4),
            "glcm_angles": (0, 45, 90, 135),
            "sobel_bins": 18,
            "meta": "GLCM + Sobel + Softmax LogReg",
        }, None
    except Exception as exc:
        return None, f"Lỗi khi nạp checkpoint `{ckpt_path.name}`: {type(exc).__name__}: {exc}"


def predict_glcm_sobel_logreg(m, img: np.ndarray, with_viz: bool = True) -> dict:
    t0 = time.perf_counter()
    if m["extract_fn"] is not None:
        feat = np.asarray(m["extract_fn"](img), dtype=np.float64).reshape(1, -1)
    else:
        glcm_vec, _ = compute_glcm_summary(
            img,
            levels=m["glcm_levels"],
            distances=m["glcm_distances"],
            angles_deg=m["glcm_angles"],
        )
        _, sobel_hist = compute_sobel_features(img, n_bins=m["sobel_bins"])
        feat = np.concatenate([glcm_vec, sobel_hist]).reshape(1, -1)

    if m["scaler"] is not None:
        feat = m["scaler"].transform(feat)
    pred_id = int(m["clf"].predict(feat)[0])
    probs = m["clf"].predict_proba(feat)[0] if hasattr(m["clf"], "predict_proba") else None
    ms = (time.perf_counter() - t0) * 1000.0

    result = {
        "label_id": pred_id,
        "probs": probs,
        "ms": ms,
        "meta": m["meta"],
        "viz_items": [],
    }
    if with_viz:
        result.update(_build_glcm_sobel_viz(img, sobel_bins=m["sobel_bins"]))
    return result


METHODS = [
    ("LBP + SVM", "pp5_lbp_svm", load_lbp_svm, predict_lbp_svm),
    ("Custom 4-Block CNN", "pp2_custom_cnn", load_cnn, predict_cnn),
    ("GLCM + Sobel + LogReg", "pp3_glcm_sobel_logreg", load_glcm_sobel_logreg, predict_glcm_sobel_logreg),
]

HOW = {
    "LBP + SVM (TV1)": (
        "1) Tính mã LBP₈,₁ (P=8, R=1) và ánh xạ về 59 uniform bins.  \n"
        "2) Chia ảnh 200x200 thành lưới 2x2 ô (4 × 59 = 236 chiều), chuẩn hóa L1 rồi lấy căn bậc 2 (biến đổi Hellinger).  \n"
        "3) Phân loại đa lớp bằng SVM nhân RBF (One-vs-One, C=10, γ=24)."
    ),
    "Custom 4-Block CNN (TV2)": (
        "1) Ảnh xám 1×200×200, chuẩn hóa z-score theo mean/std của tập Train (μ=0.5027, σ=0.2135).  \n"
        "2) 4 khối tích chập (1→16→32→64→128) gồm Conv3x3 + BatchNorm + ReLU + MaxPool2d (360.678 tham số).  \n"
        "3) AdaptiveAvgPool(4×4) → Dropout(0.4) → FC 2048→128→6 → Softmax, giải thích bằng Block 1 Feature Map & Grad-CAM."
    ),
    "GLCM + Sobel + Logistic Regression (TV3)": (
        "1) Nhánh GLCM: quét ma trận đồng xuất hiện đa khoảng cách & đa hướng, trích xuất 4 thống kê Haralick (Contrast, Homogeneity, Energy, Correlation).  \n"
        "2) Nhánh Sobel 3×3: tính biên độ gradient |∇I| và hướng cạnh θ mod 180° để lập histogram năng lượng hướng cạnh toàn cục.  \n"
        "3) Ghép đặc trưng, chuẩn hóa và phân loại đa lớp bằng Logistic Regression (Softmax)."
    ),
}


@st.cache_resource
def get_model(key: str):
    loader = next(m[2] for m in METHODS if m[1] == key)
    return loader()


def _render_visuals(viz_items: list[dict], extra_chart=None, extra_chart_caption: str = "", extra_stats=None):
    if len(viz_items) == 1:
        st.image(viz_items[0]["image"], caption=viz_items[0]["caption"], width=220)
    elif len(viz_items) >= 2:
        cols = st.columns(len(viz_items))
        for c, item in zip(cols, viz_items):
            with c:
                st.image(item["image"], caption=item["caption"], width=170)

    if extra_chart is not None:
        st.caption(extra_chart_caption)
        st.bar_chart(extra_chart, height=140)
    if extra_stats:
        summary = " | ".join(f"**{k}:** {v:.3f}" for k, v in extra_stats.items())
        st.caption(f"GLCM (TB): {summary}")


def main():
    st.set_page_config(page_title="NEU-CLS Demo", layout="wide")
    st.title("Phân loại khuyết tật bề mặt thép (NEU-CLS)")
    st.caption(
        "Demo phân loại 1 ảnh bề mặt thép vào 6 lớp khuyết tật (không có lớp không khuyết tật): "
        + ", ".join(f"{c} ({CLASS_NAMES[c]})" for c in CLASS_CODES)
    )

    test_samples = load_test_samples()
    ctrl_col1, ctrl_col2 = st.columns([3, 2])
    with ctrl_col1:
        if test_samples:
            input_mode = st.radio(
                "Nguồn ảnh đầu vào",
                ["Tải ảnh lên", "Chọn ảnh mẫu (tập Test)"],
                horizontal=True,
            )
        else:
            input_mode = "Tải ảnh lên"
    with ctrl_col2:
        show_viz = st.checkbox("Hiển thị trực quan hóa đặc trưng", value=True)

    img_source = None
    source_name = ""
    true_code = None

    if input_mode == "Tải ảnh lên":
        uploaded = st.file_uploader("Tải lên ảnh bề mặt thép", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is not None:
            img_source = uploaded
            source_name = uploaded.name
    else:
        sel_col1, sel_col2 = st.columns(2)
        available_codes = [c for c in CLASS_CODES if c in test_samples]
        with sel_col1:
            selected_code = st.selectbox(
                "Lớp khuyết tật (tập Test)",
                available_codes,
                format_func=lambda c: f"{c} — {CLASS_NAMES[c]}",
            )
        with sel_col2:
            selected_file = st.selectbox("Ảnh mẫu", test_samples[selected_code])
        img_source = DATA_DIR / selected_file
        source_name = selected_file
        true_code = selected_code

    if img_source is None:
        st.info("Hãy tải ảnh lên hoặc chọn một ảnh mẫu từ tập Test để bắt đầu dự đoán.")
        return

    try:
        img, info = preprocess_image(img_source)
    except ValueError as exc:
        st.error(str(exc))
        return

    if info["resized"]:
        w, h = info["orig_size"]
        st.warning(
            f"Ảnh gốc có kích thước {w}x{h} ({info['orig_mode']}): "
            "đã chuyển sang grayscale và resize về 200x200 (bilinear)."
        )

    st.divider()
    prev_col, meta_col = st.columns([1, 3])
    with prev_col:
        st.image(img, caption="Ảnh đầu vào (Grayscale 200x200)", width=220)
    with meta_col:
        st.markdown(f"**Tệp ảnh:** `{source_name}`")
        w, h = info["orig_size"]
        st.markdown(f"**Kích thước gốc:** `{w}x{h}` (`{info['orig_mode']}`) -> chuẩn hóa `200x200` grayscale")
        st.markdown(f"**Độ sáng (0..255):** trung bình `{img.mean():.1f}`, độ lệch chuẩn `{img.std():.1f}`")
        if true_code is not None:
            st.markdown(f"**Nhãn thực tế (Ground Truth):** `{true_code}` — {CLASS_NAMES[true_code]}")

    st.divider()
    for col, (name, key, _, predict_fn) in zip(st.columns(len(METHODS)), METHODS):
        with col:
            st.subheader(name)
            model, err = get_model(key)
            if model is None:
                st.info(err)
                if key == "pp3_glcm_sobel_logreg" and show_viz:
                    preview = _build_glcm_sobel_viz(img)
                    st.caption("Xem trước đặc trưng GLCM + Sobel trên ảnh đầu vào (đặt file trọng số TV3 để dự đoán lớp):")
                    _render_visuals(
                        preview["viz_items"],
                        extra_chart=preview["extra_chart"],
                        extra_chart_caption=preview["extra_chart_caption"],
                        extra_stats=preview["extra_stats"],
                    )
                continue

            res = predict_fn(model, img, with_viz=show_viz)
            pred_code = CLASS_CODES[res["label_id"]]
            conf_str = (
                f" ({res['probs'][res['label_id']] * 100:.1f}%)"
                if res["probs"] is not None
                else ""
            )

            if true_code is not None:
                if pred_code == true_code:
                    st.success(f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}  \n✓ Đúng nhãn")
                else:
                    st.error(
                        f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}  \n"
                        f"✗ Sai nhãn (đáp án: {true_code})"
                    )
            else:
                st.success(f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}")

            if res["probs"] is not None:
                st.bar_chart(pd.Series(res["probs"], index=CLASS_CODES), height=180)

            st.caption(f"Thời gian suy luận: {res['ms']:.1f} ms ({res['meta']})")
            if res.get("fallback_note"):
                st.caption(res["fallback_note"])

            if show_viz:
                _render_visuals(
                    res.get("viz_items", []),
                    extra_chart=res.get("extra_chart"),
                    extra_chart_caption=res.get("extra_chart_caption", ""),
                    extra_stats=res.get("extra_stats"),
                )

    with st.expander("Cách hoạt động của từng phương pháp"):
        for name, md in HOW.items():
            st.markdown(f"**{name}**  \n{md}")


if __name__ == "__main__":
    main()
