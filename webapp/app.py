"""Streamlit demo: classify one steel-surface image (NEU-CLS, 6 classes) with 3 methods side by side."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "neucls"
RESULTS = ROOT / "results"
sys.path.insert(0, str(ROOT / "kaggle_dataset"))
from shared_protocol_utils import CLASS_CODES, CLASS_NAMES, compute_uniform_lbp_map, extract_spatial_lbp  # noqa: E402


# ---------- preprocessing (PROTOCOL.md: grayscale uint8, 200x200) ----------
def preprocess(file):
    img = Image.open(file).convert("L")
    resized = img.size != (200, 200)
    if resized:
        img = img.resize((200, 200), Image.BILINEAR)
    return np.asarray(img, dtype=np.uint8), resized


# ---------- registry: each method = (name, load, predict) ----------
# load() -> model or None (None = no weights / no torch). predict(model, img) -> (probs or None, label_id)
def load_lbp_knn():
    f = RESULTS / "pp1_lbp_knn" / "lbp_knn_model.npz"
    if not f.exists():
        return None
    d = np.load(f)
    return {"X": d["X_train"], "y": d["y_train"], "k": int(d["k"][0]), "metric": str(d["metric"][0])}


def predict_lbp_knn(m, img):
    q = extract_spatial_lbp(img, grid=(4, 4))  # 4x4 grid x 59 bins = 944 dims, same as training
    X, d = m["X"], None
    if m["metric"] == "chi2":
        d = 0.5 * (((X - q) ** 2) / (X + q + 1e-8)).sum(axis=1)
    elif m["metric"] == "manhattan":
        d = np.abs(X - q).sum(axis=1)
    else:
        d = np.linalg.norm(X - q, axis=1)
    nn_idx = np.argpartition(d, m["k"] - 1)[: m["k"]]
    votes = np.bincount(m["y"][nn_idx], minlength=6)
    # k=1 -> votes are one-hot, which is not a real probability: show the label only
    return (votes / m["k"] if m["k"] > 1 else None), int(votes.argmax())


def _load_torch_ckpt(subdir, fname):
    """Return (torch, checkpoint) or None if torch or the .pth file is missing."""
    f = RESULTS / subdir / fname
    if not f.exists():
        return None
    try:
        import torch
        return torch, torch.load(f, map_location="cpu", weights_only=True)
    except Exception:
        return None


def load_cnn():
    r = _load_torch_ckpt("pp2_custom_cnn", "custom_cnn_best.pth")
    if r is None:
        return None
    torch, ck = r
    nn = torch.nn

    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
    # ponytail: architecture copied from the training notebook; must match the checkpoint (use_bn=True assumed)
    net = nn.Sequential(blk(1, 16), blk(16, 32), blk(32, 64), blk(64, 128), nn.AdaptiveAvgPool2d(4), nn.Flatten(),
                        nn.Dropout(0.4), nn.Linear(2048, 128), nn.ReLU(True), nn.Dropout(0.4), nn.Linear(128, 6))
    try:
        net.load_state_dict(ck["state_dict"])
    except Exception:
        return None  # layout differs from training notebook -> treat as "no model" instead of crashing
    return {"torch": torch, "net": net.eval(), "mean": ck["train_mean"], "std": ck["train_std"]}


def predict_cnn(m, img):
    t = m["torch"]
    x = (t.from_numpy(img).float()[None, None] / 255 - m["mean"]) / m["std"]  # mean/std from train split only
    with t.no_grad():
        p = t.softmax(m["net"](x), 1)[0].numpy()
    return p, int(p.argmax())


def load_resnet():
    r = _load_torch_ckpt("pp3_resnet18", "resnet18_best.pth")
    if r is None:
        return None
    torch, ck = r
    try:
        from torchvision import models
        net = models.resnet18(weights=None)  # weights=None: no download, our checkpoint has all weights
        net.fc = torch.nn.Linear(net.fc.in_features, 6)
        net.load_state_dict(ck["state_dict"])
    except Exception:
        return None
    return {"torch": torch, "net": net.eval()}


def predict_resnet(m, img):
    t = m["torch"]
    x = t.from_numpy(img).float()[None, None] / 255
    x = t.nn.functional.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False).repeat(1, 3, 1, 1)
    mean, std = t.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), t.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    with t.no_grad():
        p = t.softmax(m["net"]((x - mean) / std), 1)[0].numpy()
    return p, int(p.argmax())


METHODS = [  # to add a method: write load_x / predict_x and append one row here
    ("LBP + KNN", "pp1_lbp_knn", load_lbp_knn, predict_lbp_knn),
    ("4-block CNN", "pp2_custom_cnn", load_cnn, predict_cnn),
    ("ResNet-18", "pp3_resnet18", load_resnet, predict_resnet),
]
HOW = {
    "LBP + KNN": "1) Compare each pixel with its 8 neighbours -> 8-bit code -> 59 uniform bins.  \n"
                 "2) Split into 4x4 regions, concatenate histograms (944-d).  \n3) KNN with chi-square distance, vote of k neighbours.",
    "4-block CNN": "1) Grayscale 200x200, normalise with train mean/std.  \n"
                   "2) 4 x (Conv3x3 + BN + ReLU + MaxPool) learn filters from data.  \n3) Pool -> FC 128 -> 6 logits -> softmax.",
    "ResNet-18": "1) Resize to 224x224, replicate to 3 channels, ImageNet normalisation.  \n"
                 "2) ImageNet-pretrained ResNet-18 with residual blocks, fine-tuned.  \n3) New FC layer 512 -> 6 -> softmax.",
}


@st.cache_resource  # load once per server process; Streamlit reruns the script on every interaction
def get_model(key):
    return next(m for m in METHODS if m[1] == key)[2]()


# ---------- UI ----------
st.set_page_config(page_title="NEU-CLS demo", layout="wide")
st.title("Steel surface defect classification (NEU-CLS)")
st.write("Classify one steel-surface image into 1 of 6 defect classes: Cr, In, Pa, PS, RS, Sc.  \n"
         "Three methods run on the same input: LBP + KNN, 4-block CNN, ResNet-18.")

tab_demo, tab_res = st.tabs(["Demo", "Experimental results"])
with tab_demo:
    up = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "bmp"])
    if up is None:
        st.info("Upload an image to start.")
    else:
        img, resized = preprocess(up)
        if resized:
            st.warning(f"Image was not 200x200: converted to grayscale and resized to 200x200 (bilinear).")
        st.image(img, caption="Input (grayscale 200x200)", width=240)
        for col, (name, key, _, predict) in zip(st.columns(3), METHODS):
            with col:
                st.subheader(name)
                model = get_model(key)
                if model is None:
                    st.info(f"Chưa có model cho phương pháp này (cần chạy notebook trên Kaggle và đặt file .pth vào neucls/results/{key}/)")
                    continue
                t0 = time.perf_counter()
                probs, c = predict(model, img)
                ms = (time.perf_counter() - t0) * 1000
                st.success(f"**{CLASS_CODES[c]}** - {CLASS_NAMES[CLASS_CODES[c]]}")
                if probs is not None:
                    st.bar_chart(pd.Series(probs, index=CLASS_CODES), height=180)
                else:
                    st.caption("k=1: the vote is a single neighbour, so no probability is shown.")
                st.caption(f"Inference time: {ms:.1f} ms (this machine, includes feature extraction)")
        with st.expander("How each method works"):
            for name, md in HOW.items():
                st.markdown(f"**{name}**  \n{md}")
        with st.expander("LBP map of the input image"):
            lbp = compute_uniform_lbp_map(img)
            st.image((lbp.astype(np.float32) / 58 * 255).astype(np.uint8), caption="Uniform LBP codes (0..58) scaled to 0..255", width=240)

with tab_res:
    f = RESULTS / "summary_table.csv"
    if f.exists():
        df = pd.read_csv(f)
        st.dataframe(df, hide_index=True)
        pend = df.loc[df["status"] != "Done", "method"].tolist()
        if pend:
            st.warning("Pending (no results yet): " + ", ".join(pend))
    else:
        st.info("summary_table.csv not found.")
    cm = RESULTS / "figures" / "confusion_matrices_3methods.png"
    if cm.exists():
        st.image(str(cm), caption="Confusion matrices (test set)")
