"""Scores of the SA-UNet 5-fold ensemble on the test set 01-20 (FOV pixels, threshold 0.5),
the mean ± std of the single folds, and the 2nd human observer for reference."""
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

from drive_seg.data import N_FOLDS, load_split

RUNS = [Path(f"runs/saunet-full_foldt{k}") for k in range(N_FOLDS)]


def scores(p, y, thr=0.5):
    pred = p >= thr
    tp, fp = int(np.sum(pred & y)), int(np.sum(pred & ~y))
    fn, tn = int(np.sum(~pred & y)), int(np.sum(~pred & ~y))
    m = {"Acc": (tp + tn) / y.size, "Prec": tp / (tp + fp), "Rec": tp / (tp + fn), "Spec": tn / (tn + fp),
         "Dice": 2 * tp / (2 * tp + fp + fn), "IoU": tp / (tp + fp + fn)}
    if len(np.unique(p)) > 2:
        m["AUC"] = roc_auc_score(y, p)
    return m, (tp, fn, fp, tn)


def show(m):
    return "  ".join(f"{k} {v:.3f}" for k, v in m.items())


def main():
    test = load_split("data", "test")
    y = np.concatenate([r.gt[r.fov].astype(bool) for r in test])
    folds = [np.concatenate([np.load(d / "test_pred" / f"{r.id}_prob.npy").astype(np.float32)[r.fov]
                             for r in test]) for d in RUNS]

    m, (tp, fn, fp, tn) = scores(np.mean(folds, axis=0), y)
    print(f"SA-UNet ensemble: {show(m)}")
    print(f"  confusion: TP {tp:,}  FN {fn:,}  FP {fp:,}  TN {tn:,}  (FOV pixels {y.size:,})")
    per = [scores(p, y)[0] for p in folds]
    print("  single folds: " + "  ".join(
        f"{k} {np.mean([q[k] for q in per]):.3f}±{np.std([q[k] for q in per]):.3f}" for k in m))

    obs2 = np.concatenate([(np.array(Image.open(f"data/test/2nd_manual/{r.id}_manual2.gif").convert("L")) > 127)[r.fov]
                           for r in test]).astype(np.float32)
    print(f"2nd observer:     {show(scores(obs2, y)[0])}")


if __name__ == "__main__":
    main()
