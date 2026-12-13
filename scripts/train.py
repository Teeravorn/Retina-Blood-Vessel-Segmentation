"""Train SA-UNet on whole DRIVE images for one fold and test it on 01-20.

    python train.py --fold 0     # -> runs/saunet-full_foldt0
"""
import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from drive_seg.data import N_FOLDS, FullImageDataset, make_split
from drive_seg.infer import predict_full, save_png
from drive_seg.metrics import compute_metrics
from drive_seg.models import DIVISOR, SAUNet, count_params

MODEL_KWARGS = {"base": 16, "drop_prob": 0.18, "block_size": 7}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fold", type=int, choices=range(N_FOLDS), required=True)
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--images", type=int, default=80, help="augmented images per epoch")
    ap.add_argument("--size", type=int, default=592, help="square size images are zero-padded to")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-5)
    ap.add_argument("--val-every", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    return 1 - ((2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)).mean()


def evaluate(model, records, device):
    probs = [predict_full(model, r.img, device) for r in records]
    return probs, compute_metrics(probs, [r.gt for r in records], [r.fov for r in records])


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_recs, val_recs, test_recs = make_split(args.data, args.fold)
    assert args.size % DIVISOR == 0 and args.size >= max(max(r.img.shape) for r in train_recs)
    model = SAUNet(**MODEL_KWARGS).to(device)
    print(f"train {[r.id for r in train_recs]}\nval   {[r.id for r in val_recs]}")
    print(f"SA-UNet: {count_params(model):,} parameters on {device}")

    run_dir = Path(args.out) / f"saunet-full_foldt{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(
        {"model_kwargs": MODEL_KWARGS, "params": count_params(model), "args": vars(args),
         "split": {"train": [r.id for r in train_recs], "val": [r.id for r in val_recs],
                   "test": [r.id for r in test_recs]}}, indent=2))

    dataset = FullImageDataset(train_recs, args.size, args.images, seed=args.seed)
    loader = DataLoader(dataset, batch_size=args.batch, num_workers=0, pin_memory=True, drop_last=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.01)

    best_dice, history, t0 = -1.0, [], time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + dice_loss(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        row = {"epoch": epoch, "loss": total / len(loader), "lr": sched.get_last_lr()[0]}

        if epoch % args.val_every == 0 or epoch == args.epochs:
            _, m = evaluate(model, val_recs, device)
            row |= {"val_Dice": m["Dice"], "val_IoU": m["IoU"], "val_AUC": m["AUC"]}
            if m["Dice"] > best_dice:
                best_dice = m["Dice"]
                torch.save(model.state_dict(), run_dir / "best.pt")
                row["best"] = "*"
        history.append(row)
        val = f"  val Dice {row['val_Dice']:.4f} {row.get('best', '')}" if "val_Dice" in row else ""
        print(f"ep {epoch:3d} loss {row['loss']:.4f}{val}  [{time.time() - t0:.0f}s]", flush=True)

    with open(run_dir / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "loss", "lr", "val_Dice", "val_IoU", "val_AUC", "best"])
        w.writeheader()
        w.writerows(history)

    # test the best checkpoint on 01-20
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    probs, pooled = evaluate(model, test_recs, device)
    pred_dir = run_dir / "test_pred"
    pred_dir.mkdir(exist_ok=True)
    per_image = {}
    for r, p in zip(test_recs, probs):
        per_image[r.id] = compute_metrics(p, r.gt, r.fov)
        np.save(pred_dir / f"{r.id}_prob.npy", p.astype(np.float16))
        save_png((p >= 0.5) & r.fov, pred_dir / f"{r.id}_bin.png")
    (run_dir / "metrics.json").write_text(json.dumps(
        {"fold": args.fold, "best_val_Dice": best_dice, "train_seconds": time.time() - t0,
         "test_pooled": pooled, "test_per_image": per_image}, indent=2, default=float))
    print("TEST 01-20: " + "  ".join(f"{k} {v:.4f}" for k, v in pooled.items()))


if __name__ == "__main__":
    main()
