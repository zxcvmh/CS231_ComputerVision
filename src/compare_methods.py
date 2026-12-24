"""Đối chứng 3 phương pháp trên cùng tập Test: Accuracy, Wilson CI, Exact McNemar (+ Holm) và bảng tổng hợp."""

from itertools import combinations
from pathlib import Path
import sys

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_utils import mcnemar_exact, summarize_test, wilson_ci
from src.protocol_utils import CLASS_CODES

METHOD_DISPLAY = {
    "pp1_lbp_svm": "PP1: LBP + SVM",
    "pp2_custom_cnn": "PP2: Custom 4-Block CNN",
    "pp3_glcm_sobel_logreg": "PP3: GLCM + Sobel + LogReg",
}


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Hiệu chỉnh đa kiểm định theo phương pháp Holm step-down."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def _read_efficiency(method_dir: Path) -> tuple[float | None, float | None]:
    """Đọc độ trễ CPU (ms/ảnh) và kích thước mô hình (MB) nếu phương pháp có file efficiency_summary.csv."""
    eff_csv = method_dir / "efficiency_summary.csv"
    if not eff_csv.exists():
        return None, None
    row = pd.read_csv(eff_csv).iloc[0]
    ms = float(row["cpu_ms_mean"]) if "cpu_ms_mean" in row else None
    if "model_size_mb" in row:
        size_mb = float(row["model_size_mb"])
    elif "model_size_kb" in row:
        size_mb = round(float(row["model_size_kb"]) / 1024.0, 4)
    else:
        size_mb = None
    return ms, size_mb


def main() -> None:
    """Tổng hợp kết quả các phương pháp, xuất summary_table.csv và pairwise_mcnemar.csv."""
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO_ROOT / "results"
    splits = pd.read_csv(REPO_ROOT / "data" / "splits.csv")
    test_df = splits.loc[splits["split"] == "test"].set_index("filename").sort_index()
    val_df = splits.loc[splits["split"] == "val"].set_index("filename").sort_index()
    assert len(test_df) == 270 and len(val_df) == 270

    preds = {}
    summary_rows = []
    for f in sorted(res_dir.glob("*/preds_test.csv")):
        mdir = f.parent
        key = mdir.name
        df = pd.read_csv(f).set_index("filename").sort_index()
        assert len(df) == 270 and set(df.index) == set(test_df.index), f"{f}: sai tập tên ảnh Test"
        assert (df["y_true"] == test_df["label"]).all(), f"{f}: sai nhãn chuẩn y_true"
        preds[key] = df

        m_test = summarize_test(df["y_true"], df["y_pred"], CLASS_CODES)
        val_f1 = None
        val_csv = mdir / "preds_val.csv"
        if val_csv.exists():
            pv = pd.read_csv(val_csv).set_index("filename").sort_index()
            if len(pv) == 270 and set(pv.index) == set(val_df.index):
                val_f1 = summarize_test(val_df["label"], pv["y_pred"], CLASS_CODES)["macro_f1"]

        ms_per_img, size_mb = _read_efficiency(mdir)
        lo, hi = wilson_ci(m_test["correct"], m_test["n"])
        summary_rows.append({
            "method_key": key,
            "method": METHOD_DISPLAY.get(key, key),
            "val_macro_f1": round(val_f1, 6) if val_f1 is not None else None,
            "correct": m_test["correct"],
            "n": m_test["n"],
            "test_acc": round(m_test["accuracy"], 6),
            "ci_lo": round(lo, 6),
            "ci_hi": round(hi, 6),
            "test_macro_f1": round(m_test["macro_f1"], 6),
            "cpu_ms_per_image": ms_per_img,
            "model_size_mb": size_mb,
        })

    assert preds, f"Không tìm thấy preds_test.csv nào trong {res_dir}"
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(res_dir / "summary_table.csv", index=False)
    print(summary_df.to_string(index=False))

    names = list(preds)
    if len(names) < 2:
        print("\nChưa đủ 2 phương pháp để chạy kiểm định McNemar.")
        return

    y_ref = preds[names[0]]["y_true"]
    pairs = [
        {"method_a": a, "method_b": b, **mcnemar_exact(y_ref, preds[a]["y_pred"], preds[b]["y_pred"])}
        for a, b in combinations(names, 2)
    ]
    out = pd.DataFrame(pairs).rename(columns={"p_value": "p_raw"})
    out["p_holm"] = holm_adjust(out["p_raw"].to_numpy())
    out.to_csv(res_dir / "pairwise_mcnemar.csv", index=False)

    mat = pd.DataFrame(np.nan, index=names, columns=names)
    for r in out.itertuples():
        mat.loc[r.method_a, r.method_b] = mat.loc[r.method_b, r.method_a] = r.p_holm
    print("\nMa trận p-value Exact McNemar (đã hiệu chỉnh Holm):")
    print(mat.round(4).to_string())


if __name__ == "__main__":
    main()
