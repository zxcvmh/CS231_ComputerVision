"""Kiểm thử đơn vị cho các hàm đánh giá thống kê, làm nhiễu Robustness và so sánh 3 phương pháp."""

import subprocess
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.eval_utils import ROBUSTNESS_GRID, corrupt, evaluate_robustness, mcnemar_exact, summarize_test, wilson_ci


def test_wilson() -> None:
    """Kiểm tra khoảng tin cậy Wilson 95% khớp giá trị lý thuyết."""
    lo, hi = wilson_ci(242, 270)
    assert abs(lo - 0.854) < 0.002 and abs(hi - 0.927) < 0.002, (lo, hi)


def test_mcnemar() -> None:
    """Kiểm tra kiểm định Exact McNemar hai phía với các mẫu bất đồng cố định."""
    y = np.zeros(10, int)
    a = np.zeros(10, int)
    for n_b, p in [(5, 0.0625), (6, 0.03125)]:
        b = a.copy()
        b[:n_b] = 1
        r = mcnemar_exact(y, a, b)
        assert r["b"] == n_b and r["c"] == 0 and abs(r["p_value"] - p) < 1e-12, r
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_corrupt() -> None:
    """Kiểm tra 12 phép làm nhiễu giữ nguyên kiểu uint8, kích thước (200, 200) và tính lặp lại theo seed."""
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (200, 200), dtype=np.uint8)
    for kind, level in ROBUSTNESS_GRID:
        out = corrupt(img, kind, level, 7)
        assert out.dtype == np.uint8 and out.shape == img.shape, (kind, level)
        assert np.array_equal(out, corrupt(img, kind, level, 7)), (kind, level)
    assert not np.array_equal(corrupt(img, "noise", 10, 1), corrupt(img, "noise", 10, 2))
    bright = np.full((200, 200), 250, np.uint8)
    assert corrupt(bright, "brightness", 40, 0).max() == 255
    assert corrupt(np.full((4, 4), 10, np.uint8), "brightness", -40, 0).max() == 0


def test_summarize_and_robustness() -> None:
    """Kiểm tra tóm tắt chỉ số từng lớp (kể cả khi thiếu mẫu lớp d) và bảng Robustness."""
    y = np.array([0, 0, 1, 1, 2, 2])
    s = summarize_test(y, np.array([0, 0, 1, 2, 2, 2]), ["a", "b", "c", "d"])
    assert s["correct"] == 5 and s["per_class_recall"]["b"] == 0.5
    imgs = np.zeros((6, 200, 200), np.uint8)
    df = evaluate_robustness(lambda _: y, imgs, y)
    assert len(df) == 1 + len(ROBUSTNESS_GRID) and (df["accuracy"] == 1).all()


def test_compare_methods_real_preds() -> None:
    """Kiểm tra script compare_methods.py chạy thành công trên dữ liệu thật của cả 3 phương pháp."""
    out = subprocess.run([sys.executable, str(REPO_ROOT / "src" / "compare_methods.py")], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stderr


if __name__ == "__main__":
    for fn_name, fn in list(globals().items()):
        if fn_name.startswith("test_"):
            fn()
            print("OK", fn_name)
