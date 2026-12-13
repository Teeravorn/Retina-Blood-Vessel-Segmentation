"""Dice, IoU (threshold) and AUC (probabilities), pooled over FOV pixels."""
import numpy as np
from sklearn.metrics import roc_auc_score


def compute_metrics(probs, gts, fovs, thr=0.5) -> dict:
    """probs / gts / fovs: one image or a list of images; pixels of all images are pooled."""
    if not isinstance(probs, (list, tuple)):
        probs, gts, fovs = [probs], [gts], [fovs]
    p = np.concatenate([np.asarray(a, np.float32)[f] for a, f in zip(probs, fovs)])
    y = np.concatenate([np.asarray(g)[f] > 0 for g, f in zip(gts, fovs)])
    pred = p >= thr
    tp, fp, fn = int(np.sum(pred & y)), int(np.sum(pred & ~y)), int(np.sum(~pred & y))
    return {"Dice": 2 * tp / (2 * tp + fp + fn), "IoU": tp / (tp + fp + fn), "AUC": float(roc_auc_score(y, p))}
