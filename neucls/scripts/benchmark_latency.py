"""Fair CPU end-to-end latency (batch=1, 1 thread) & model size benchmark."""

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

torch.set_num_threads(1)

PROJECT_DIR = Path(r"C:\CS231\NEU_CLS_Project")
KAGGLE_DIR = PROJECT_DIR / "kaggle_dataset"
RAW_DATA_DIR = Path(r"C:\CS231\NEU-CLS")
RESULTS_DIR = PROJECT_DIR / "results"

sys.path.insert(0, str(KAGGLE_DIR))
from shared_protocol_utils import extract_spatial_lbp, load_gray_uint8


def bench_fn(fn, warmup=10, iters=100) -> float:
    for _ in range(warmup):
        fn()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    return ((time.perf_counter() - t0) * 1000.0) / iters


def main() -> None:
    splits_df = pd.read_csv(KAGGLE_DIR / "splits.csv")
    sample_path = RAW_DATA_DIR / splits_df[splits_df["split"] == "test"].iloc[0]["filename"]
    rows = []

    # 1. PP1: Spatial LBP + KNN
    knn_path = RESULTS_DIR / "pp1_lbp_knn" / "lbp_knn_model.npz"
    if knn_path.exists():
        data = np.load(knn_path, allow_pickle=False)
        X_tr = data["X_train"]
        y_tr = data["y_train"]
        k = int(data["k"][0])
        metric = str(data["metric"][0])

        def run_pp1():
            img = load_gray_uint8(sample_path)
            q = extract_spatial_lbp(img, grid=(4, 4))
            if metric == "manhattan":
                dists = np.abs(X_tr - q).sum(axis=1)
            elif metric == "chi2":
                dists = 0.5 * (((X_tr - q) ** 2) / (X_tr + q + 1e-8)).sum(axis=1)
            else:
                dists = np.linalg.norm(X_tr - q, axis=1)
            nn_idx = np.argpartition(dists, kth=k - 1)[:k]
            _ = int(np.bincount(y_tr[nn_idx], minlength=6).argmax())

        ms = bench_fn(run_pp1)
        rows.append({
            "method_key": "pp1_lbp_knn",
            "ms_per_image": round(ms, 3),
            "model_size_mb": round(knn_path.stat().st_size / (1024 * 1024), 3),
        })

    # 2. PP2: Custom 4-Block CNN
    cnn_path = RESULTS_DIR / "pp2_custom_cnn" / "custom_cnn_best.pth"
    if cnn_path.exists():
        ckpt = torch.load(cnn_path, map_location="cpu", weights_only=True)
        class Custom4BlockCNN(nn.Module):
            def __init__(self, use_bn=True, dropout=0.4):
                super().__init__()
                def blk(ic, oc):
                    ls = [nn.Conv2d(ic, oc, 3, padding=1)]
                    if use_bn: ls.append(nn.BatchNorm2d(oc))
                    ls.extend([nn.ReLU(inplace=True), nn.MaxPool2d(2)])
                    return nn.Sequential(*ls)
                self.block1, self.block2 = blk(1, 16), blk(16, 32)
                self.block3, self.block4 = blk(32, 64), blk(64, 128)
                self.pool = nn.AdaptiveAvgPool2d((4, 4))
                self.classifier = nn.Sequential(
                    nn.Flatten(), nn.Dropout(dropout), nn.Linear(2048, 128),
                    nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(128, 6),
                )
            def forward(self, x):
                return self.classifier(self.pool(self.block4(self.block3(self.block2(self.block1(x))))))

        m2 = Custom4BlockCNN(use_bn=ckpt["use_bn"], dropout=ckpt["dropout"])
        m2.load_state_dict(ckpt["state_dict"])
        m2.eval()
        tf2 = transforms.Compose([transforms.ToTensor(), transforms.Normalize([ckpt["train_mean"]], [ckpt["train_std"]])])

        def run_pp2():
            arr = load_gray_uint8(sample_path)
            ten = tf2(Image.fromarray(arr, mode="L")).unsqueeze(0)
            with torch.no_grad():
                _ = int(m2(ten).argmax(dim=1).item())

        ms = bench_fn(run_pp2)
        rows.append({
            "method_key": "pp2_custom_cnn",
            "ms_per_image": round(ms, 3),
            "model_size_mb": round(cnn_path.stat().st_size / (1024 * 1024), 3),
        })

    # 3. PP3: ResNet-18
    r18_path = RESULTS_DIR / "pp3_resnet18" / "resnet18_best.pth"
    if r18_path.exists():
        ckpt = torch.load(r18_path, map_location="cpu", weights_only=True)
        m3 = models.resnet18(weights=None)
        m3.fc = nn.Linear(m3.fc.in_features, 6)
        m3.load_state_dict(ckpt["state_dict"])
        m3.eval()
        tf3 = transforms.Compose([
            transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

        def run_pp3():
            arr = load_gray_uint8(sample_path)
            ten = tf3(Image.fromarray(arr, mode="L")).unsqueeze(0)
            with torch.no_grad():
                _ = int(m3(ten).argmax(dim=1).item())

        ms = bench_fn(run_pp3)
        rows.append({
            "method_key": "pp3_resnet18",
            "ms_per_image": round(ms, 3),
            "model_size_mb": round(r18_path.stat().st_size / (1024 * 1024), 3),
        })

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "latency_summary.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
