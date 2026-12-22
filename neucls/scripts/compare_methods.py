"""Compare all methods on the frozen test split: accuracy + Wilson CI, pairwise exact McNemar (Holm-corrected).

Usage: python compare_methods.py [results_dir]   (default: neucls/results)
"""
import sys
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kaggle_dataset"))
from eval_utils import mcnemar_exact, wilson_ci  # noqa: E402


def holm(p):
    """Holm step-down adjusted p-values (same order as input)."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])  # enforce monotonicity
        adj[i] = min(1.0, running)
    return adj


def main():
    res_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results"
    splits = pd.read_csv(ROOT / "kaggle_dataset" / "splits.csv")
    test_files = set(splits.loc[splits["split"] == "test", "filename"])
    assert len(test_files) == 270, len(test_files)

    preds = {}
    for f in sorted(res_dir.glob("*/preds_test.csv")):
        df = pd.read_csv(f).set_index("filename").sort_index()
        assert len(df) == 270 and set(df.index) == test_files, f"{f}: filenames do not match splits.csv test"
        preds[f.parent.name] = df
    assert preds, f"no preds_test.csv under {res_dir}"
    names = list(preds)
    y = preds[names[0]]["y_true"]
    for n in names:
        assert (preds[n]["y_true"] == y).all(), f"{n}: y_true differs"

    rows = []
    for n in names:
        k = int((preds[n]["y_pred"] == y).sum())
        lo, hi = wilson_ci(k, len(y))
        rows.append({"method": n, "correct": k, "n": len(y), "accuracy": k / len(y), "ci_lo": lo, "ci_hi": hi})
    print(pd.DataFrame(rows).round(4).to_string(index=False))

    if len(names) < 2:
        print("\nOnly 1 method found: cannot compare. CI only.")
        return
    pairs = [{"method_a": a, "method_b": b, **mcnemar_exact(y, preds[a]["y_pred"], preds[b]["y_pred"])} for a, b in combinations(names, 2)]
    out = pd.DataFrame(pairs).rename(columns={"p_value": "p_raw"})
    out["p_holm"] = holm(out["p_raw"])
    out.to_csv(res_dir / "pairwise_mcnemar.csv", index=False)
    mat = pd.DataFrame(np.nan, index=names, columns=names)
    for r in out.itertuples():
        mat.loc[r.method_a, r.method_b] = mat.loc[r.method_b, r.method_a] = r.p_holm
    print("\nPairwise McNemar exact, Holm-adjusted p:")
    print(mat.round(4).to_string())
    print(f"\nWrote {res_dir / 'pairwise_mcnemar.csv'}")


if __name__ == "__main__":
    main()
