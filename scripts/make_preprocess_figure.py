"""Method 2 preprocessing step by step on image 21 (green -> CLAHE -> gamma -> standardise).
Writes figures/preprocessing/dl_preprocess_steps.png and prints the slide numbers."""
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from drive_seg.data import preprocess

RID = "21"
OUT = Path("figures/preprocessing")
OUT.mkdir(parents=True, exist_ok=True)
BLUE = "#2563EB"


def main():
    rgb = np.array(Image.open(f"data/training/images/{RID}_training.tif").convert("RGB"))
    fov = np.array(Image.open(f"data/training/mask/{RID}_training_mask.gif").convert("L")) > 127
    gt = np.array(Image.open(f"data/training/1st_manual/{RID}_manual1.gif").convert("L")) > 127
    vessel, bg = gt & fov, ~gt & fov

    green = rgb[..., 1]
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green)
    gamma = (clahe.astype(np.float32) / 255.0) ** (1.0 / 1.2)
    mu, sd = gamma[fov].mean(), gamma[fov].std()
    z = (gamma - mu) / (sd + 1e-6)
    z[~fov] = 0.0
    assert np.allclose(z, preprocess(rgb, fov), atol=1e-5)    # same as the training code

    gap = lambda a: a[bg].mean() - a[vessel].mean()
    print(f"image {RID}: background - vessel mean gap  green {gap(green.astype(float)):.1f}  "
          f"CLAHE {gap(clahe.astype(float)):.1f}  (0-255)")
    print(f"gamma 1.2: 0.25 -> {0.25 ** (1 / 1.2):.2f}, 0.81 -> {0.81 ** (1 / 1.2):.2f}")
    print(f"after gamma, inside FOV: mean {mu:.2f}, std {sd:.2f}; "
          f"vessel mean {gamma[vessel].mean():.2f} -> z {z[vessel].mean():.2f}, "
          f"background mean {gamma[bg].mean():.2f} -> z {z[bg].mean():.2f}")

    panels = [(rgb, "Input", None), (green, "1. Green", "gray"), (clahe, "2. CLAHE", "gray"),
              (gamma, "3. Gamma 1.2", "gray"), (z, "4. Standardised", "gray")]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.6), gridspec_kw={"wspace": 0.25})
    for ax, (img, title, cmap) in zip(axes, panels):
        kw = {"vmin": -3, "vmax": 3} if title.startswith("4") else {}
        ax.imshow(img, cmap=cmap, **kw)
        ax.set_axis_off()
        ax.set_title(title, color=BLUE, fontsize=15, fontweight="bold", y=-0.16)
    for a, b in zip(axes[:-1], axes[1:]):
        pa, pb = a.get_position(), b.get_position()
        y = pa.y0 + pa.height / 2
        fig.patches.append(matplotlib.patches.FancyArrow(pa.x1 + 0.004, y, pb.x0 - pa.x1 - 0.012, 0, width=0.012,
                                                         head_width=0.05, head_length=0.008, color=BLUE,
                                                         length_includes_head=True, transform=fig.transFigure))
    fig.savefig(OUT / "dl_preprocess_steps.png", dpi=150, bbox_inches="tight", facecolor="white")
    print("saved", OUT / "dl_preprocess_steps.png")


if __name__ == "__main__":
    main()
