"""Analysis-slide figures and numbers for the SA-UNet 5-fold ensemble on 01-20.

Per-image scores, error maps (white = correct, red = false vessel, blue = missed), thick vs thin vessel recall
(also for the 2nd observer), zoomed crops and inference time. Writes figures/analysis/.
"""
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from scipy import ndimage as ndi

from drive_seg.data import load_split
from drive_seg.infer import load_run, predict_full

NAME = "saunet-full"
OUT = Path("figures/analysis")
OUT.mkdir(parents=True, exist_ok=True)
K8 = np.ones((3, 3), bool)
# test images the team agreed to show for every method: Pros 02, 16, 19 and Cons 08, 14, 17
TEAM_IDS = ["02", "16", "19", "08", "14", "17"]

# zoom regions (x0, y0) of 170 x 176 px, the same aspect as a DRIVE image; picked by eye on the error maps
CROP_W, CROP_H, ZOOM = 170, 176, 3
CROPS = {
    "pro1": ("02", 380, 170),   # thick vessels at the optic disc
    "pro2": ("19", 240, 270),   # thin branches in the centre
    "pro3": ("02", 205, 200),   # background around the macula
    "con1": ("20", 90, 380),    # red rims along thick vessels
    "con2": ("11", 230, 20),    # missed thin vessels (blue)
    "con3": ("11", 0, 190),     # false patch beside the optic disc
}


def scores(pred, gt, fov):
    """Dice, recall, precision, FP and FN counts inside the FOV."""
    p, g = pred[fov], gt[fov].astype(bool)
    tp, fp, fn = (p & g).sum(), (p & ~g).sum(), (~p & g).sum()
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fn), tp / (tp + fp), fp, fn


def error_map(pred, gt, fov):
    pred, gt = pred & fov, gt.astype(bool) & fov
    out = np.zeros(pred.shape + (3,), np.uint8)
    out[pred & gt] = (255, 255, 255)
    out[pred & ~gt] = (230, 30, 30)
    out[~pred & gt] = (40, 120, 255)
    return out


def error_types(preds, gts, fovs):
    """Pooled recall on thick / thin vessels and the share of false pixels within 1 px of a true vessel."""
    c = dict(thick=0, thick_tp=0, thin=0, thin_tp=0, fp=0, fp_near=0, fn=0, fn_thin=0, bg=0)
    for p, g, fov in zip(preds, gts, fovs):
        fov = fov.astype(bool)
        g, p = g.astype(bool) & fov, p & fov
        thick = ndi.binary_opening(g, structure=K8)          # vessel parts at least 3 px wide
        thin = g & ~thick
        fp, fn = p & ~g, ~p & g
        c["thick"] += thick.sum(); c["thick_tp"] += (p & thick).sum()
        c["thin"] += thin.sum(); c["thin_tp"] += (p & thin).sum()
        c["fp"] += fp.sum(); c["fp_near"] += (fp & ndi.binary_dilation(g, K8)).sum()
        c["fn"] += fn.sum(); c["fn_thin"] += (fn & thin).sum()
        c["bg"] += (fov & ~g).sum()
    return c


def save_crops(test, probs, ids):
    for name, (i, x0, y0) in CROPS.items():
        r = test[ids.index(i)]
        box = (x0, y0, x0 + CROP_W, y0 + CROP_H)
        size = (CROP_W * ZOOM, CROP_H * ZOOM)
        rgb = Image.open(f"data/test/images/{i}_test.tif").convert("RGB")
        rgb.crop(box).resize(size, Image.LANCZOS).save(OUT / f"m2_{name}_input.png")
        err = Image.fromarray(error_map(probs[ids.index(i)] >= 0.5, r.gt, r.fov))
        err.crop(box).resize(size, Image.NEAREST).save(OUT / f"m2_{name}_errors.png")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test = load_split("data", "test")
    ids = [r.id for r in test]
    probs = [np.mean([np.load(f"runs/{NAME}_foldt{k}/test_pred/{i}_prob.npy").astype(np.float32)
                      for k in range(5)], axis=0) for i in ids]
    s = {r.id: scores(p >= 0.5, r.gt, r.fov) for r, p in zip(test, probs)}
    order = sorted(s, key=lambda i: s[i][0])
    print("5-fold ensemble per test image (worst -> best):")
    for i in order:
        d, rec, prec, fp, fn = s[i]
        print(f"  {i}: Dice {d:.3f}  recall {rec:.3f}  precision {prec:.3f}  FP {fp:,}  FN {fn:,}")
    for i in dict.fromkeys(order[:3] + order[-3:] + TEAM_IDS):
        r = test[ids.index(i)]
        Image.fromarray(error_map(probs[ids.index(i)] >= 0.5, r.gt, r.fov)).save(OUT / f"dl_test{i}_errors.png")
        Image.open(f"data/test/images/{i}_test.tif").convert("RGB").save(OUT / f"test{i}_input.png")

    gts, fovs = [r.gt for r in test], [r.fov for r in test]
    obs2 = [np.asarray(Image.open(f"data/test/2nd_manual/{i}_manual2.gif").convert("L")) > 127 for i in ids]
    for who, preds in (("SA-UNet", [p >= 0.5 for p in probs]), ("2nd observer", obs2)):
        c = error_types(preds, gts, fovs)
        print(f"{who}: thick-vessel recall {c['thick_tp'] / c['thick']:.3f} "
              f"(thick = {c['thick'] / (c['thick'] + c['thin']):.0%} of vessel pixels), "
              f"thin-vessel recall {c['thin_tp'] / c['thin']:.3f}; "
              f"false pixels within 1 px of a true vessel {c['fp_near'] / c['fp']:.1%}, "
              f"others = {(c['fp'] - c['fp_near']) / c['bg']:.2%} of background; "
              f"missed pixels on thin vessels {c['fn_thin'] / c['fn']:.1%}")
    save_crops(test, probs, ids)

    model = load_run(f"runs/{NAME}_foldt0", device)
    for _ in range(3):
        predict_full(model, test[0].img, device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    t0 = time.perf_counter()
    for r in test:
        predict_full(model, r.img, device)
    torch.cuda.synchronize() if device.type == "cuda" else None
    print(f"Inference: {(time.perf_counter() - t0) / len(test) * 1000:.0f} ms per image on {device} (one model)")


if __name__ == "__main__":
    main()
