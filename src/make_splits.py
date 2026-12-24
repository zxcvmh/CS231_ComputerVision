"""Sinh bộ chia tập 70/15/15 chống rò rỉ ảnh trùng SHA-256 (manifest.csv, classes.json, splits.csv) và ảnh EDA."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.protocol_utils import CLASS_CODES, CLASS_NAMES, CLASS_TO_ID, load_gray_uint8


def build_manifest_and_splits(raw_data_dir: Path, out_data_dir: Path, seed: int = 42) -> pd.DataFrame:
    """Quét 1.800 ảnh NEU-CLS, gom nhóm ảnh trùng SHA-256 vào tập Train và chia 70/15/15 theo từng lớp."""
    if not raw_data_dir.exists():
        raise FileNotFoundError(f"Không tìm thấy thư mục NEU-CLS: {raw_data_dir}")

    records = []
    for img_path in sorted(raw_data_dir.glob("*.bmp")):
        code = img_path.name.split("_")[0]
        if code not in CLASS_TO_ID:
            raise ValueError(f"Mã lớp không hợp lệ '{code}' ở tệp {img_path.name}")
        _ = load_gray_uint8(img_path)
        records.append({
            "filename": img_path.name,
            "class_code": code,
            "class_name": CLASS_NAMES[code],
            "label": CLASS_TO_ID[code],
            "sha256": hashlib.sha256(img_path.read_bytes()).hexdigest(),
        })

    manifest_df = pd.DataFrame(records)
    assert len(manifest_df) == 1800, f"Kỳ vọng 1.800 ảnh, nhận được {len(manifest_df)}"

    # Phát hiện ảnh trùng tuyệt đối theo SHA-256 để khóa vào tập Train.
    sha_counts = manifest_df["sha256"].value_counts()
    dup_hashes = sorted(sha_counts[sha_counts > 1].index.tolist())
    dup_map = {h: f"dup_{i + 1}" for i, h in enumerate(dup_hashes)}
    manifest_df["is_exact_dup"] = manifest_df["sha256"].isin(dup_hashes)
    manifest_df["dup_group"] = manifest_df["sha256"].map(dup_map).fillna("")

    out_data_dir.mkdir(parents=True, exist_ok=True)
    with open(out_data_dir / "classes.json", "w", encoding="utf-8") as f:
        json.dump(
            {"class_codes": CLASS_CODES, "class_to_id": CLASS_TO_ID, "class_names": CLASS_NAMES},
            f,
            indent=2,
            ensure_ascii=False,
        )
    manifest_df.to_csv(out_data_dir / "manifest.csv", index=False)

    split_parts = []
    rng = np.random.RandomState(seed)

    for code in CLASS_CODES:
        cls_df = manifest_df[manifest_df["class_code"] == code].copy()
        dup_rows = cls_df[cls_df["is_exact_dup"]].copy()
        non_dup_rows = cls_df[~cls_df["is_exact_dup"]].copy()

        # Đưa toàn bộ ảnh trùng SHA-256 vào tập Train trước khi tách Val và Test.
        dup_rows["split"] = "train"
        remaining_train = 210 - len(dup_rows)
        assert remaining_train >= 0

        non_dup_train, non_dup_temp = train_test_split(
            non_dup_rows, train_size=remaining_train, random_state=seed, shuffle=True
        )
        non_dup_val, non_dup_test = train_test_split(
            non_dup_temp, test_size=45, random_state=seed, shuffle=True
        )
        non_dup_train = non_dup_train.copy()
        non_dup_val = non_dup_val.copy()
        non_dup_test = non_dup_test.copy()
        non_dup_train["split"] = "train"
        non_dup_val["split"] = "val"
        non_dup_test["split"] = "test"

        cls_split = pd.concat([dup_rows, non_dup_train, non_dup_val, non_dup_test], ignore_index=True)

        # Tạo tập con Low-Data lồng nhau: train_25 (52/lớp) nằm trong train_50 (105/lớp).
        train_indices = cls_split[cls_split["split"] == "train"].index.to_numpy()
        perm = rng.permutation(train_indices)
        idx_50 = set(perm[:105].tolist())
        idx_25 = set(perm[:52].tolist())
        cls_split["train_50"] = [i in idx_50 for i in cls_split.index]
        cls_split["train_25"] = [i in idx_25 for i in cls_split.index]
        split_parts.append(cls_split)

    splits_df = pd.concat(split_parts, ignore_index=True)[
        ["filename", "class_code", "class_name", "label", "split", "train_50", "train_25", "is_exact_dup"]
    ]

    # Kiểm chứng cân bằng lớp 210/45/45 và cấu trúc lồng nhau của Low-Data.
    assert len(splits_df) == 1800 and splits_df["filename"].nunique() == 1800
    for split_name, expected_n in [("train", 210), ("val", 45), ("test", 45)]:
        sub = splits_df[splits_df["split"] == split_name]
        for code in CLASS_CODES:
            cnt = int((sub["class_code"] == code).sum())
            assert cnt == expected_n, f"{split_name}/{code}: kỳ vọng {expected_n}, nhận {cnt}"
    assert int(splits_df["train_50"].sum()) == 630 and int(splits_df["train_25"].sum()) == 312
    assert (splits_df[splits_df["train_25"]]["train_50"]).all()
    assert (splits_df[splits_df["train_50"]]["split"] == "train").all()
    assert (splits_df[splits_df["is_exact_dup"]]["split"] == "train").all()

    splits_df.to_csv(out_data_dir / "splits.csv", index=False)
    print(f"Đã lưu manifest.csv và splits.csv tại {out_data_dir} (dup_groups={len(dup_hashes)})")
    return splits_df


def generate_eda_figures(splits_df: pd.DataFrame, raw_data_dir: Path, fig_dir: Path) -> None:
    """Vẽ bộ 4 hình EDA cơ bản trên tập NEU-CLS (mẫu 6 lớp, cặp trùng, thách thức và phân bố độ sáng)."""
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(9, 5.8))
    for ax, code in zip(axes.flat, CLASS_CODES):
        row = splits_df[(splits_df["class_code"] == code) & (splits_df["split"] == "train")].iloc[0]
        img = load_gray_uint8(raw_data_dir / row["filename"])
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{CLASS_NAMES[code]} ({code})", fontsize=11, fontweight="bold", color="#1E293B")
        ax.axis("off")
    fig.suptitle("NEU-CLS: 6 Steel Surface Defect Classes (200x200 Grayscale)", fontsize=13, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_6_classes.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    dups = splits_df[splits_df["is_exact_dup"]].sort_values("filename")
    if len(dups) >= 2:
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))
        for ax, (_, row) in zip(axes, dups.iloc[:2].iterrows()):
            img = load_gray_uint8(raw_data_dir / row["filename"])
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_title(f"{row['filename']} (split: {row['split']})", fontsize=10, fontweight="bold", color="#0F766E")
            ax.axis("off")
        fig.suptitle("Exact SHA-256 Duplicate Detected & Grouped into Train", fontsize=11.5, fontweight="bold", color="#1E293B")
        fig.tight_layout()
        fig.savefig(fig_dir / "eda_duplicate_pair.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.2))
    challenge_items = [
        (splits_df[(splits_df["class_code"] == "Sc") & (splits_df["split"] == "train")].iloc[0]["filename"], "Intra-class: Scratches (sample A)"),
        (splits_df[(splits_df["class_code"] == "Sc") & (splits_df["split"] == "train")].iloc[12]["filename"], "Intra-class: Scratches (sample B)"),
        (splits_df[(splits_df["class_code"] == "Cr") & (splits_df["split"] == "train")].iloc[0]["filename"], "Inter-class: Crazing (Cr)"),
        (splits_df[(splits_df["class_code"] == "RS") & (splits_df["split"] == "train")].iloc[0]["filename"], "Inter-class: Rolled-in Scale (RS)"),
    ]
    for ax, (fname, title) in zip(axes.flat, challenge_items):
        img = load_gray_uint8(raw_data_dir / fname)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{title}\n({fname})", fontsize=9.5, fontweight="bold", color="#1E293B")
        ax.axis("off")
    fig.suptitle("Visual Challenges in NEU-CLS", fontsize=12.5, fontweight="bold", color="#0F172A")
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_challenges.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    train_df = splits_df[splits_df["split"] == "train"]
    means_by_cls = {c: [] for c in CLASS_CODES}
    for _, row in train_df.iterrows():
        img = load_gray_uint8(raw_data_dir / row["filename"])
        means_by_cls[row["class_code"]].append(float(img.mean()))

    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    colors = ["#0F766E", "#1E293B", "#C2410C", "#0284C7", "#7C3AED", "#D97706"]
    bp = ax.boxplot(
        [means_by_cls[c] for c in CLASS_CODES],
        tick_labels=[f"{c}\n({CLASS_NAMES[c]})" for c in CLASS_CODES],
        patch_artist=True,
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_ylabel("Mean Pixel Intensity (0-255)", fontsize=10, fontweight="bold")
    ax.set_title("Mean Brightness Distribution Across 6 Classes (Train Split, n=1260)", fontsize=11.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "eda_brightness_hist.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu 4 hình EDA tại {fig_dir}")


def main() -> None:
    """Chạy tạo chia tập và vẽ hình EDA từ dòng lệnh."""
    parser = argparse.ArgumentParser(description="Tạo splits.csv chuẩn nhóm và ảnh EDA NEU-CLS")
    parser.add_argument("--raw-dir", type=Path, default=REPO_ROOT / "data" / "NEU-CLS", help="Thư mục ảnh .bmp gốc")
    parser.add_argument("--out-data-dir", type=Path, default=REPO_ROOT / "data", help="Thư mục lưu splits.csv")
    parser.add_argument("--fig-dir", type=Path, default=REPO_ROOT / "results" / "eda", help="Thư mục lưu hình EDA")
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên")
    args = parser.parse_args()

    splits_df = build_manifest_and_splits(args.raw_dir, args.out_data_dir, seed=args.seed)
    generate_eda_figures(splits_df, args.raw_dir, args.fig_dir)


if __name__ == "__main__":
    main()
