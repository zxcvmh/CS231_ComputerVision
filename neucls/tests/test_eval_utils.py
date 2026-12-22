"""Run: python neucls/tests/test_eval_utils.py (pytest also works)."""
import subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_dataset"))
from eval_utils import corrupt, evaluate_robustness, mcnemar_exact, summarize_test, wilson_ci, ROBUSTNESS_GRID


def test_wilson():
    lo, hi = wilson_ci(242, 270)
    assert abs(lo - 0.854) < 0.002 and abs(hi - 0.927) < 0.002, (lo, hi)


def test_mcnemar():
    y = np.zeros(10, int)
    a = np.zeros(10, int)                      # A always right
    for n_b, p in [(5, 0.0625), (6, 0.03125)]:
        b = a.copy(); b[:n_b] = 1               # B wrong on n_b images -> b=n_b, c=0
        r = mcnemar_exact(y, a, b)
        assert r["b"] == n_b and r["c"] == 0 and abs(r["p_value"] - p) < 1e-12, r
    assert mcnemar_exact(y, a, a)["p_value"] == 1.0


def test_corrupt():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (200, 200), dtype=np.uint8)
    for kind, level in ROBUSTNESS_GRID:
        o = corrupt(img, kind, level, 7)
        assert o.dtype == np.uint8 and o.shape == img.shape, (kind, level)
        assert np.array_equal(o, corrupt(img, kind, level, 7)), (kind, level)  # same seed -> identical
    assert not np.array_equal(corrupt(img, "noise", 10, 1), corrupt(img, "noise", 10, 2))
    bright = np.full((200, 200), 250, np.uint8)
    assert corrupt(bright, "brightness", 40, 0).max() == 255 and corrupt(np.full((4, 4), 10, np.uint8), "brightness", -40, 0).max() == 0


def test_summarize_and_robustness():
    y = np.array([0, 0, 1, 1, 2, 2])
    s = summarize_test(y, np.array([0, 0, 1, 2, 2, 2]), ["a", "b", "c", "d"])  # class d absent: must not crash
    assert s["correct"] == 5 and s["per_class_recall"]["b"] == 0.5
    imgs = np.zeros((6, 200, 200), np.uint8)
    df = evaluate_robustness(lambda x: y, imgs, y)
    assert len(df) == 1 + len(ROBUSTNESS_GRID) and (df["accuracy"] == 1).all()


def test_compare_methods_real_preds():
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "compare_methods.py")], capture_output=True, text=True)
    print(out.stdout)
    assert out.returncode == 0, out.stderr


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("OK", name)
