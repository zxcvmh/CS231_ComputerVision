"""Ứng dụng Web Demo Streamlit phân loại 1 ảnh khuyết tật bề mặt thép (NEU-CLS) song song theo 3 phương pháp."""

import random
import sys
import time
from pathlib import Path

import altair as alt
import matplotlib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics.pairwise import chi2_kernel, linear_kernel, rbf_kernel
from sklearn.svm import SVC

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.protocol_utils import CLASS_CODES, CLASS_NAMES, _NEIGHBOR_OFFSETS, extract_spatial_lbp

RESULTS_DIR = REPO_ROOT / "results"
SPLITS_PATH = REPO_ROOT / "data" / "splits.csv"
DATA_DIR = REPO_ROOT / "data" / "NEU-CLS"


def _apply_colormap(norm_2d: np.ndarray, cmap_name: str) -> np.ndarray:
    """Ánh xạ ma trận chuẩn hóa [0, 1] sang ảnh RGB uint8 theo bảng màu matplotlib."""
    rgba = matplotlib.colormaps[cmap_name](np.clip(norm_2d, 0.0, 1.0))
    return (rgba[..., :3] * 255.0).astype(np.uint8)


def _draw_grid_overlay(
    rgb: np.ndarray,
    grid: tuple[int, int],
    color: tuple[int, int, int] = (30, 144, 255),
) -> np.ndarray:
    """Vẽ đường chia lưới không gian lên ảnh RGB minh họa vùng trích đặc trưng LBP."""
    out = rgb.copy()
    gh, gw = grid
    h, w = out.shape[:2]
    for r in range(1, gh):
        y = (r * h) // gh
        out[max(0, y - 1) : min(h, y + 1), :] = color
    for c in range(1, gw):
        x = (c * w) // gw
        out[:, max(0, x - 1) : min(w, x + 1)] = color
    return out


def preprocess_image(source):
    """Đọc ảnh đầu vào và chuẩn hóa về ảnh xám uint8 kích thước 200x200 theo quy ước nhóm."""
    try:
        img = Image.open(source)
        img.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Không thể đọc tệp ảnh hợp lệ: {exc}") from exc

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
    """Tải danh sách ảnh thuộc tập Test theo từng lớp từ data/splits.csv."""
    if not SPLITS_PATH.exists() or not DATA_DIR.exists():
        return {}
    df = pd.read_csv(SPLITS_PATH)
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


def compute_sobel_features(img_u8: np.ndarray, n_bins: int = 9) -> tuple[np.ndarray, np.ndarray]:
    """Tính đạo hàm Sobel 3x3 thuần NumPy (khớp OpenCV BORDER_REFLECT_101) và vector 12 chiều."""
    p = np.pad(img_u8.astype(np.float32), 1, mode="reflect")
    gx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    )
    gy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    )
    mag = np.hypot(gx, gy)
    # Gấp hướng biên về [0, 180) độ vì biên sáng-tối và tối-sáng cùng phương.
    ang = np.degrees(np.arctan2(gy, gx)) % 180.0
    hist, _ = np.histogram(ang, bins=n_bins, range=(0.0, 180.0), weights=mag)
    hist = (hist / (hist.sum() + 1e-8)).astype(np.float32)
    stats = np.array([mag.mean(), mag.std(), np.percentile(mag, 95)], dtype=np.float32)
    return mag, np.concatenate([hist, stats])


def compute_glcm_summary(
    img_u8: np.ndarray,
    levels: int = 32,
    distances: tuple[int, ...] = (1, 2, 4, 8),
    angles_rad: tuple[float, ...] = (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
) -> np.ndarray:
    """Tính ma trận GLCM đối xứng thuần NumPy (khớp skimage) trả về vector 48 chiều."""
    q = np.clip((img_u8.astype(np.float32) / 256.0 * levels).astype(np.int32), 0, levels - 1)
    i_grid, j_grid = np.indices((levels, levels), dtype=np.float64)
    diff = i_grid - j_grid
    diff_sq = diff * diff
    diff_abs = np.abs(diff)
    inv_diff_sq = 1.0 / (1.0 + diff_sq)
    i_idx = np.arange(levels, dtype=np.float64)

    prop_names = ("contrast", "dissimilarity", "homogeneity", "ASM", "energy", "correlation")
    props: dict[str, list[list[float]]] = {k: [] for k in prop_names}
    h, w = q.shape

    for d in distances:
        row_vals: dict[str, list[float]] = {k: [] for k in prop_names}
        for ang in angles_rad:
            # Làm tròn độ lệch theo công thức sin/cos để khớp chính xác với skimage.graycomatrix.
            dy = int(round(np.sin(ang) * d))
            dx = int(round(np.cos(ang) * d))
            r0, r1 = max(0, -dy), min(h, h - dy)
            c0, c1 = max(0, -dx), min(w, w - dx)
            a = q[r0:r1, c0:c1]
            b = q[r0 + dy : r1 + dy, c0 + dx : c1 + dx]
            flat = a.ravel() * levels + b.ravel()
            p = np.bincount(flat, minlength=levels * levels).reshape(levels, levels).astype(np.float64)
            p = p + p.T
            p /= p.sum() + 1e-12

            row_vals["contrast"].append(float(np.sum(diff_sq * p)))
            row_vals["dissimilarity"].append(float(np.sum(diff_abs * p)))
            row_vals["homogeneity"].append(float(np.sum(inv_diff_sq * p)))
            asm = float(np.sum(p * p))
            row_vals["ASM"].append(asm)
            row_vals["energy"].append(float(np.sqrt(asm)))

            pi = p.sum(axis=1)
            pj = p.sum(axis=0)
            mu_i = float(np.sum(i_idx * pi))
            mu_j = float(np.sum(i_idx * pj))
            var_i = float(np.sum(((i_idx - mu_i) ** 2) * pi))
            var_j = float(np.sum(((i_idx - mu_j) ** 2) * pj))
            if var_i > 1e-15 and var_j > 1e-15:
                corr = float(np.sum((i_grid - mu_i) * (j_grid - mu_j) * p)) / float(np.sqrt(var_i * var_j))
            else:
                corr = 1.0
            row_vals["correlation"].append(corr)

        for k in prop_names:
            props[k].append(row_vals[k])

    feats = []
    for k in prop_names:
        arr = np.asarray(props[k], dtype=np.float64)
        feats.append(arr.mean(axis=1))
        feats.append(arr.max(axis=1) - arr.min(axis=1))

    return np.concatenate(feats).astype(np.float32)


def _check_and_load_torch_ckpt(subdir: str, fname: str):
    """Kiểm tra tồn tại checkpoint trước khi import torch để báo lỗi rõ ràng nếu thiếu môi trường."""
    ckpt_path = RESULTS_DIR / subdir / fname
    if not ckpt_path.exists():
        return None, f"Chưa có tệp trọng số (`results/{subdir}/{fname}`)."
    try:
        import torch
    except ImportError as exc:
        return None, f"Chưa cài đặt thư viện `{exc.name}` để chạy mô hình học sâu."

    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    except Exception as exc:
        return None, f"Không thể đọc checkpoint `{fname}`: {type(exc).__name__}: {exc}"

    return {"torch": torch, "ckpt": ckpt}, None


def _svm_gram(xq: np.ndarray, xref: np.ndarray, kernel: str, gamma: float) -> np.ndarray:
    """Tính ma trận kernel giữa mẫu truy vấn và tập huấn luyện cho SVM."""
    if kernel == "chi2":
        return chi2_kernel(xq, xref, gamma=gamma)
    if kernel == "rbf":
        return rbf_kernel(xq, xref, gamma=gamma)
    return linear_kernel(xq, xref)


def load_lbp_svm():
    """Nạp mô hình PP1 (LBP + SVM) từ file .npz và hiệu chỉnh xác suất."""
    npz_path = RESULTS_DIR / "pp1_lbp_svm" / "lbp_svm_model.npz"
    if not npz_path.exists():
        return None, "Chưa có tệp trọng số (`results/pp1_lbp_svm/lbp_svm_model.npz`)."
    try:
        d = np.load(npz_path, allow_pickle=False)
        x_train = d["X_train"].astype(np.float64)
        y_train = d["y_train"].astype(int)
        g = int(d["g"][0])
        kernel = str(d["kernel"][0])
        c_val = float(d["C"][0])
        gamma = float(d["gamma"][0])
        k_tr = _svm_gram(x_train, x_train, kernel, gamma)
        clf = SVC(C=c_val, kernel="precomputed", random_state=42).fit(k_tr, y_train)
        cal = CalibratedClassifierCV(
            SVC(C=c_val, kernel="precomputed", random_state=42),
            cv=5,
            ensemble=False,
        ).fit(k_tr, y_train)
        return {"X": x_train, "g": g, "kernel": kernel, "gamma": gamma, "clf": clf, "cal": cal}, None
    except Exception as exc:
        return None, f"Lỗi khi nạp `{npz_path.name}`: {type(exc).__name__}: {exc}"


def predict_lbp_svm(m, img: np.ndarray, with_viz: bool = True) -> dict:
    """Suy luận một ảnh bằng PP1 và tạo bản đồ Uniform LBP kèm lưới không gian."""
    t0 = time.perf_counter()
    q = extract_spatial_lbp(img, (m["g"], m["g"])).astype(np.float64)[None]
    k_mat = _svm_gram(q, m["X"], m["kernel"], m["gamma"])
    pred_id = int(m["clf"].predict(k_mat)[0])
    probs = m["cal"].predict_proba(k_mat)[0]
    ms = (time.perf_counter() - t0) * 1000.0

    viz_item = None
    if with_viz:
        # Draw the raw 8-bit LBP code (bit p = neighbour p >= centre), same as notebooks/pp1_lbp_svm.ipynb: the 59 uniform
        # labels are unordered bin names, so scaling them to grey makes the 'non-uniform' bin (58) pure white.
        pad = np.pad(img, 1, mode="edge"); h_, w_ = img.shape; lbp_u8 = np.zeros((h_, w_), np.uint8)
        for b_, (dy, dx) in enumerate(_NEIGHBOR_OFFSETS):
            lbp_u8 |= (pad[1 + dy:1 + dy + h_, 1 + dx:1 + dx + w_] >= pad[1:1 + h_, 1:1 + w_]).astype(np.uint8) << b_
        lbp_rgb = np.stack([lbp_u8, lbp_u8, lbp_u8], axis=-1)
        viz_item = {
            "image": _draw_grid_overlay(lbp_rgb, (m["g"], m["g"])),
            "caption": f"Mã LBP₈,₁ (8-bit) + lưới {m['g']}x{m['g']}",
        }

    return {"label_id": pred_id, "probs": probs, "ms": ms, "viz_item": viz_item}


def load_cnn():
    """Nạp kiến trúc và trọng số PP2 (Custom 4-Block CNN) từ file .pth."""
    loaded, err = _check_and_load_torch_ckpt("pp2_custom_cnn", "custom_cnn_best.pth")
    if err is not None:
        return None, err

    torch = loaded["torch"]
    ck = loaded["ckpt"]
    nn = torch.nn

    # Đặt tên module con khớp với state_dict trong notebooks/pp2_custom_cnn.ipynb.
    class Custom4BlockCNN(nn.Module):
        """Mạng CNN 4 khối tích chập cho ảnh xám 200x200."""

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
    """Suy luận một ảnh bằng PP2 và tính Grad-CAM (Block 4)."""
    t = m["torch"]
    x = (t.from_numpy(img.astype(np.float32))[None, None] / 255.0 - m["mean"]) / m["std"]
    t0 = time.perf_counter()
    with t.no_grad():
        probs = t.softmax(m["net"](x), dim=1)[0].numpy()
    ms = (time.perf_counter() - t0) * 1000.0
    pred_id = int(probs.argmax())

    viz_item = None
    if with_viz:
        acts, grads = [], []
        h_fwd = m["net"].block4.register_forward_hook(lambda _mod, _inp, out: acts.append(out.detach()))
        h_bwd = m["net"].block4.register_full_backward_hook(lambda _mod, _gi, go: grads.append(go[0].detach()))
        try:
            with t.enable_grad():
                logits = m["net"](x)
                m["net"].zero_grad(set_to_none=True)
                logits[0, pred_id].backward()
        finally:
            h_fwd.remove()
            h_bwd.remove()
            m["net"].zero_grad(set_to_none=True)

        weights = grads[0].mean(dim=(2, 3), keepdim=True)
        cam = t.relu((weights * acts[0]).sum(dim=1)).squeeze().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        cam_200 = (
            np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((200, 200), Image.Resampling.BILINEAR), dtype=np.float32)
            / 255.0
        )
        heat_rgb = _apply_colormap(cam_200, "jet").astype(np.float32)
        base_rgb = np.stack([img, img, img], axis=-1).astype(np.float32)
        gradcam_rgb = np.clip(0.58 * base_rgb + 0.42 * heat_rgb, 0, 255).astype(np.uint8)
        viz_item = {"image": gradcam_rgb, "caption": "Grad-CAM (Block 4)"}

    return {"label_id": pred_id, "probs": probs, "ms": ms, "viz_item": viz_item}


def load_glcm_sobel_logreg():
    """Nạp bộ chuẩn hóa Z-score và trọng số tuyến tính PP3 từ file .npz an toàn."""
    npz_path = RESULTS_DIR / "pp3_glcm_sobel_logreg" / "glcm_sobel_logreg_model.npz"
    if not npz_path.exists():
        return None, "Chưa có tệp trọng số (`results/pp3_glcm_sobel_logreg/glcm_sobel_logreg_model.npz`)."

    try:
        with np.load(npz_path, allow_pickle=False) as d:
            feat_mode = str(d["feat_mode"][0])
            if feat_mode != "glcm_sobel":
                raise ValueError(f"Chế độ đặc trưng không hỗ trợ: {feat_mode}")
            glcm_levels = int(d["glcm_levels"][0])
            glcm_distances = tuple(int(v) for v in d["glcm_distances"])
            sobel_bins = int(d["sobel_bins"][0])
            coef = d["coef"].astype(np.float64).copy()
            intercept = d["intercept"].astype(np.float64).copy()
            scaler_mean = d["scaler_mean"].astype(np.float64).copy()
            scaler_scale = d["scaler_scale"].astype(np.float64).copy()
        return {
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "coef": coef,
            "intercept": intercept,
            "glcm_levels": glcm_levels,
            "glcm_distances": glcm_distances,
            "sobel_bins": sobel_bins,
        }, None
    except Exception as exc:
        return None, f"Lỗi khi nạp `{npz_path.name}`: {type(exc).__name__}: {exc}"


def predict_glcm_sobel_logreg(m, img: np.ndarray, with_viz: bool = True) -> dict:
    """Suy luận một ảnh bằng PP3 (GLCM 48d + Sobel 12d + Softmax) và tạo bản đồ biên Sobel."""
    t0 = time.perf_counter()
    glcm_48 = compute_glcm_summary(img, levels=m["glcm_levels"], distances=m["glcm_distances"])
    mag, sobel_12 = compute_sobel_features(img, n_bins=m["sobel_bins"])
    feat = np.concatenate([glcm_48, sobel_12]).astype(np.float64)
    feat_scaled = (feat - m["scaler_mean"]) / m["scaler_scale"]
    logits = feat_scaled @ m["coef"].T + m["intercept"]
    exp_vals = np.exp(logits - logits.max())
    probs = exp_vals / exp_vals.sum()
    pred_id = int(np.argmax(probs))
    ms = (time.perf_counter() - t0) * 1000.0

    viz_item = None
    if with_viz:
        mag_norm = mag / (np.percentile(mag, 99.5) + 1e-8)
        viz_item = {
            "image": _apply_colormap(mag_norm, "inferno"),
            "caption": "Bản đồ biên độ cạnh Sobel |∇I|",
        }
    return {"label_id": pred_id, "probs": probs, "ms": ms, "viz_item": viz_item}


METHODS = [
    ("LBP + SVM", "pp1_lbp_svm", load_lbp_svm, predict_lbp_svm),
    ("Custom 4-Block CNN", "pp2_custom_cnn", load_cnn, predict_cnn),
    ("GLCM + Sobel + LogReg", "pp3_glcm_sobel_logreg", load_glcm_sobel_logreg, predict_glcm_sobel_logreg),
]


@st.cache_resource
def get_model(key: str):
    """Lưu bộ nhớ đệm mô hình đã nạp theo khóa phương pháp."""
    loader = next(m[2] for m in METHODS if m[1] == key)
    return loader()


def _render_prob_chart(probs: np.ndarray, pred_id: int):
    """Vẽ biểu đồ xác suất 6 lớp cố định thứ tự CLASS_CODES và thang 0–100%."""
    df = pd.DataFrame({
        "Lớp": CLASS_CODES,
        "Tên": [CLASS_NAMES[c] for c in CLASS_CODES],
        "Xác suất (%)": np.round(probs * 100.0, 2),
        "Được chọn": [i == pred_id for i in range(len(CLASS_CODES))],
    })
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("Lớp:N", sort=CLASS_CODES, title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("Xác suất (%):Q", scale=alt.Scale(domain=[0, 100]), title="Xác suất (%)"),
            color=alt.condition(alt.datum["Được chọn"], alt.value("#1E6BD6"), alt.value("#CBD5E1")),
            tooltip=["Lớp", "Tên", alt.Tooltip("Xác suất (%):Q", format=".1f")],
        )
        .properties(height=180)
    )
    st.altair_chart(chart, width="stretch")


def main():
    """Khởi chạy giao diện demo Streamlit so sánh song song 3 phương pháp."""
    st.set_page_config(page_title="NEU-CLS Demo", layout="wide")
    st.title("Phân loại khuyết tật bề mặt thép (NEU-CLS)")

    test_samples = load_test_samples()
    ctrl_col1, ctrl_col2 = st.columns([3, 2])
    with ctrl_col1:
        if test_samples:
            input_mode = st.radio("Nguồn ảnh đầu vào", ["Tải ảnh lên", "Chọn ảnh mẫu (tập Test)"], horizontal=True)
        else:
            input_mode = "Tải ảnh lên"
    with ctrl_col2:
        show_viz = st.checkbox("Hiển thị trực quan hóa đặc trưng", value=True)

    img_source, source_name, true_code = None, "", None
    if input_mode == "Tải ảnh lên":
        uploaded = st.file_uploader("Tải lên ảnh bề mặt thép", type=["png", "jpg", "jpeg", "bmp"])
        if uploaded is not None:
            img_source, source_name = uploaded, uploaded.name
    else:
        available_codes = [c for c in CLASS_CODES if c in test_samples]
        if st.session_state.get("sample_class") not in available_codes:
            st.session_state["sample_class"] = available_codes[0]

        def _pick_random_sample():
            code = random.choice(available_codes)
            st.session_state["sample_class"] = code
            st.session_state["sample_file"] = random.choice(test_samples[code])

        sel_col1, sel_col2, btn_col = st.columns([2, 2, 1], vertical_alignment="bottom")
        with sel_col1:
            selected_code = st.selectbox(
                "Lớp khuyết tật (tập Test)",
                available_codes,
                key="sample_class",
                format_func=lambda c: f"{c} — {CLASS_NAMES[c]}",
            )
        class_files = test_samples[selected_code]
        if st.session_state.get("sample_file") not in class_files:
            st.session_state["sample_file"] = class_files[0]
        with sel_col2:
            selected_file = st.selectbox("Ảnh mẫu", class_files, key="sample_file")
        with btn_col:
            st.button("Chọn ngẫu nhiên", on_click=_pick_random_sample, width="stretch")

        img_source, source_name, true_code = DATA_DIR / selected_file, selected_file, selected_code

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
        st.warning(f"Ảnh gốc kích thước {w}x{h} ({info['orig_mode']}): đã chuyển grayscale và resize về 200x200.")

    method_outputs = []
    for name, key, _, predict_fn in METHODS:
        model, err = get_model(key)
        if model is None:
            method_outputs.append((name, key, None, err))
        else:
            method_outputs.append((name, key, predict_fn(model, img, with_viz=show_viz), None))

    prev_col, meta_col = st.columns([1, 4])
    with prev_col:
        st.image(img, caption="Ảnh đầu vào (200x200)", width="stretch")
    with meta_col:
        w, h = info["orig_size"]
        st.markdown(f"**Tệp ảnh:** `{source_name}` (`{w}×{h}`, `{info['orig_mode']}`)")
        if true_code is not None:
            st.markdown(f"**Nhãn thực tế:** `{true_code}` — {CLASS_NAMES[true_code]}")

        ready_preds = [(name, CLASS_CODES[res["label_id"]]) for name, _, res, _ in method_outputs if res is not None]
        if ready_preds:
            pred_codes = [c for _, c in ready_preds]
            if len(set(pred_codes)) == 1:
                consensus_code = pred_codes[0]
                verdict = ""
                if true_code is not None:
                    verdict = " — ✓ Đúng nhãn" if consensus_code == true_code else f" — ✗ Sai nhãn (đáp án: {true_code})"
                st.markdown(
                    f"**Tổng hợp ({len(ready_preds)}/{len(METHODS)} mô hình sẵn sàng):** "
                    f"Đồng thuận `{consensus_code}` ({CLASS_NAMES[consensus_code]}){verdict}"
                )
            else:
                summary_parts = " | ".join(f"{name}: `{code}`" for name, code in ready_preds)
                st.markdown(
                    f"**Tổng hợp ({len(ready_preds)}/{len(METHODS)} mô hình sẵn sàng):** "
                    f"Dự đoán khác nhau — {summary_parts}"
                )

    st.divider()
    for col, (name, _key, res, err) in zip(st.columns(len(METHODS)), method_outputs):
        with col:
            st.subheader(name)
            if res is None:
                st.info(err)
                continue

            pred_code = CLASS_CODES[res["label_id"]]
            conf_str = f" ({res['probs'][res['label_id']] * 100:.1f}%)" if res["probs"] is not None else ""

            if true_code is not None:
                if pred_code == true_code:
                    st.success(f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}  \n✓ Đúng nhãn")
                else:
                    st.error(f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}  \n✗ Sai nhãn (đáp án: {true_code})")
            else:
                st.success(f"**{pred_code}** — {CLASS_NAMES[pred_code]}{conf_str}")

            if res["probs"] is not None:
                _render_prob_chart(res["probs"], res["label_id"])
            st.caption(f"Thời gian suy luận: {res['ms']:.1f} ms")

            if show_viz and res.get("viz_item"):
                st.image(res["viz_item"]["image"], caption=res["viz_item"]["caption"], width=200)



if __name__ == "__main__":
    main()
