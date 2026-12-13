"""Dataset figures and statistics for the Dataset slides (all 40 DRIVE images, 1st observer).
Writes figures/dataset/: fig1_split, fig2_input_output, fig4_class_distribution (.png) and dataset_stats.md."""
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from drive_seg.data import N_FOLDS, load_split, make_split

OUT = Path("figures/dataset")
OUT.mkdir(parents=True, exist_ok=True)

# Reference palette (categorical slots 1-3) + neutral inks
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK, INK2 = "#c9c9c9", "#191919", "#666666"
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK, "figure.dpi": 150,
})

train = load_split("data", "training")
test = load_split("data", "test")
ids = [r.id for r in train]              # 21-40 (used by the fold figures)
recs = test + train                      # all 40 labelled images, ids 01-40
all_ids = [r.id for r in recs]
is_test = np.arange(len(recs)) < len(test)
N = len(recs)
H, W = train[0].rgb.shape[:2]
stats = []


def add(k, v):
    stats.append((k, v))


# ---------------------------------------------------------------- statistics
fov_px = np.array([r.fov.sum() for r in recs])
ves_px = np.array([(r.gt.astype(bool) & r.fov).sum() for r in recs])
ves_frac = ves_px / fov_px
pooled = ves_px.sum() / fov_px.sum()
pooled_tr = ves_px[~is_test].sum() / fov_px[~is_test].sum()
pooled_te = ves_px[is_test].sum() / fov_px[is_test].sum()

add("Image size", f"{W} x {H} px, RGB 8-bit (.tif)")
add("Training images (training/)", f"{len(train)} (ids {ids[0]}-{ids[-1]}), FOV mask + vessel label (1 observer)")
add("Test images (test/)", f"{len(test)} (ids {test[0].id}-{test[-1].id}), FOV mask + vessel labels from 2 observers "
    "(1st = ground truth, 2nd = human reference)")
add("Classes", "2 (vessel = 1, background = 0), pixel-wise binary segmentation")
add("FOV pixels per image", f"{fov_px.mean():,.0f} +/- {fov_px.std():,.0f} ({fov_px.mean() / (H * W):.1%} of the image)")
add(f"Vessel share inside FOV (pooled, {N} images)", f"{pooled:.2%}  -> background : vessel = {(1 - pooled) / pooled:.1f} : 1")
add("Vessel share inside FOV, training / test", f"{pooled_tr:.2%} / {pooled_te:.2%}")
add("Vessel share per image", f"mean {ves_frac.mean():.2%} +/- {ves_frac.std():.2%}, "
    f"min {ves_frac.min():.2%} (img {all_ids[ves_frac.argmin()]}), max {ves_frac.max():.2%} (img {all_ids[ves_frac.argmax()]})")

# vessel width: ridge of the distance transform approximates the centreline, width = 2*d - 1
widths = []
for r in recs:
    v = (r.gt.astype(bool) & r.fov).astype(np.uint8)
    d = cv2.distanceTransform(v, cv2.DIST_L2, 5)
    ridge = (v > 0) & (d >= cv2.dilate(d, np.ones((3, 3), np.uint8)) - 1e-6)
    widths.append(np.round(2 * d[ridge] - 1).clip(1, None))
widths = np.concatenate(widths)
add("Vessel width along centreline", f"median {np.median(widths):.0f} px, "
    f"<= 2 px: {np.mean(widths <= 2):.0%}, <= 4 px: {np.mean(widths <= 4):.0%}, max {widths.max():.0f} px")

# green-channel contrast
gv = np.concatenate([r.rgb[..., 1][(r.gt > 0) & r.fov] for r in recs]).astype(float)
gb = np.concatenate([r.rgb[..., 1][(r.gt == 0) & r.fov] for r in recs]).astype(float)
add("Green intensity in FOV (0-255)", f"vessel {gv.mean():.1f} +/- {gv.std():.1f}, background {gb.mean():.1f} +/- {gb.std():.1f}")

# split: 5-fold CV on 21-40 (train / val), every fold tested on 01-20
role = np.zeros((N_FOLDS, N), int)  # 0 train, 1 val, 2 test
for k in range(N_FOLDS):
    tr, va, te = make_split("data", k)
    add(f"Fold t{k}", f"train {len(tr)} | val {len(va)} ({', '.join(r.id for r in va)}) | "
        f"test {len(te)} ({te[0].id}-{te[-1].id})")
    for r in va:
        role[k, all_ids.index(r.id)] = 1
    for r in te:
        role[k, all_ids.index(r.id)] = 2
n_tr, n_va, n_te = (int((role[0] == v).sum()) for v in range(3))

# ---------------------------------------------------------------- fig 1: split
cols = [BLUE, ORANGE, AQUA]
fig, ax = plt.subplots(figsize=(12, 2.6))
for k in range(N_FOLDS):
    for j in range(N):
        ax.add_patch(plt.Rectangle((j + 0.06, N_FOLDS - 1 - k + 0.08), 0.88, 0.84,
                                   color=cols[role[k, j]], lw=0))
ax.set_xlim(0, N); ax.set_ylim(0, N_FOLDS)
ax.set_xticks(np.arange(N) + 0.5, all_ids, fontsize=7.5)
ax.set_yticks(np.arange(N_FOLDS) + 0.5, [f"Fold t{k}" for k in range(N_FOLDS)][::-1])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("DRIVE image id  (test set 01–20  |  training set 21–40)")
ax.set_title("5-fold CV on 21–40; every fold model is tested on the same 20 test images", loc="left", pad=24)
ax.legend(handles=[Patch(color=BLUE, label=f"Train ({n_tr})"), Patch(color=ORANGE, label=f"Val ({n_va})"),
                   Patch(color=AQUA, label=f"Test ({n_te}, never used in training)")], ncol=3, frameon=False,
          loc="lower right", bbox_to_anchor=(1, 1.0), fontsize=9)
fig.tight_layout()
fig.savefig(OUT / "fig1_split.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 2: input / output
show = [("21", "typical image"), ("34", "bright lesion (hardest)"), ("23", "visible choroidal vessels")]
fig, axes = plt.subplots(len(show), 5, figsize=(12, 2.75 * len(show)))
titles = ["Input: RGB fundus", "Green channel", "Network input\n(CLAHE + gamma + std.)", "FOV mask",
          "Output target: vessel label"]
for i, (rid, note) in enumerate(show):
    r = train[ids.index(rid)]
    panels = [r.rgb, r.rgb[..., 1], r.img, r.fov, r.gt]
    for j, im in enumerate(panels):
        a = axes[i, j]
        if j == 2:
            a.imshow(np.clip(im, -2.5, 2.5), cmap="gray")
        else:
            a.imshow(im, cmap=None if j == 0 else "gray")
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
        if i == 0:
            a.set_title(titles[j], fontsize=10)
    axes[i, 0].set_ylabel(f"Image {rid}\n{note}", fontsize=9, color=INK)
fig.tight_layout()
fig.savefig(OUT / "fig2_input_output.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- fig 4: class distribution
fig = plt.figure(figsize=(13, 7.2))
g = fig.add_gridspec(2, 3, height_ratios=[0.55, 1], width_ratios=[1.5, 1, 1], hspace=0.55, wspace=0.3)

# (a) pooled share
a = fig.add_subplot(g[0, :])
a.barh([0], [1 - pooled], color=GREY, height=0.5)
a.barh([0], [pooled], left=[1 - pooled + 0.002], color=BLUE, height=0.5)
a.text((1 - pooled) / 2, 0, f"Background  {1 - pooled:.1%}", ha="center", va="center", color=INK)
a.text(1 - pooled / 2 + 0.002, 0.42, f"Vessel {pooled:.1%}", ha="center", va="bottom", color=INK)
a.set_xlim(0, 1.003); a.set_ylim(-0.5, 0.8); a.set_yticks([])
a.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0%}"))
a.set_title(f"(a) Pixel classes inside the FOV, all {N} labelled images pooled  "
            f"(background : vessel = {(1 - pooled) / pooled:.1f} : 1)", loc="left")

# (b) per-image vessel share
b = fig.add_subplot(g[1, 0])
b.bar(range(N), ves_frac * 100, color=[AQUA if t else BLUE for t in is_test], width=0.75)
b.axhline(ves_frac.mean() * 100, color=INK2, lw=1, ls="--")
b.set_xticks(range(0, N, 2), all_ids[::2], fontsize=7)
b.set_xlabel("image id"); b.set_ylabel("vessel pixels in FOV (%)")
b.set_title("(b) Vessel share per image", loc="left")
b.set_ylim(0, ves_frac.max() * 100 * 1.25)
b.legend(handles=[Patch(color=AQUA, label="test 01–20"), Patch(color=BLUE, label="training 21–40"),
                  plt.Line2D([], [], color=INK2, lw=1, ls="--", label=f"mean {ves_frac.mean():.1%}")],
         frameon=False, fontsize=9, ncol=3, loc="upper left", handlelength=1.4, columnspacing=1.0)
b.grid(axis="y", color="#e6e6e6", lw=0.8); b.set_axisbelow(True)

# (c) vessel width
c = fig.add_subplot(g[1, 1])
groups = [widths <= 2, (widths > 2) & (widths <= 4), widths > 4]
share = [g_.mean() * 100 for g_ in groups]
c.bar(range(3), share, color=BLUE, width=0.6)
for i, s in enumerate(share):
    c.text(i, s + 1, f"{s:.0f}%", ha="center", va="bottom", color=INK)
c.set_xticks(range(3), ["1-2 px\n(capillaries)", "3-4 px", "5+ px\n(main vessels)"], fontsize=9)
c.set_ylim(0, max(share) * 1.15)
c.set_xlabel("approx. vessel width"); c.set_ylabel("% of centreline length")
c.set_title("(c) Most vessels are thin", loc="left")
c.grid(axis="y", color="#e6e6e6", lw=0.8); c.set_axisbelow(True)

# (d) intensity overlap
d = fig.add_subplot(g[1, 2])
bins = np.arange(0, 257, 4)
d.hist(gb, bins=bins, density=True, color=GREY, label="background")
d.hist(gv, bins=bins, density=True, histtype="step", color=BLUE, lw=2, label="vessel")
d.set_xlabel("green-channel intensity"); d.set_ylabel("density")
d.set_yticks([])
d.set_title("(d) Vessel / background overlap", loc="left")
d.legend(frameon=False, fontsize=9)
fig.savefig(OUT / "fig4_class_distribution.png", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- stats file
md = ["# DRIVE dataset statistics (this project's copy)", "", "| Item | Value |", "|---|---|"]
md += [f"| {k} | {v} |" for k, v in stats]
md += ["", "| Image | FOV px | Vessel px | Vessel % in FOV |", "|---|---|---|---|"]
md += [f"| {i} | {f:,} | {v:,} | {v / f:.2%} |" for i, f, v in zip(all_ids, fov_px, ves_px)]
(OUT / "dataset_stats.md").write_text("\n".join(md) + "\n", encoding="utf-8")
print("\n".join(md))
