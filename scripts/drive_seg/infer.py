"""Whole-image inference and checkpoint loading."""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .models import DIVISOR, SAUNet


@torch.no_grad()
def predict_full(model, img: np.ndarray, device) -> np.ndarray:
    """Vessel probability for a whole (H, W) image, reflect-padded to a multiple of DIVISOR."""
    model.eval()
    h, w = img.shape
    x = torch.from_numpy(img)[None, None].to(device)
    x = F.pad(x, (0, (-w) % DIVISOR, 0, (-h) % DIVISOR), mode="reflect")
    return torch.sigmoid(model(x))[0, 0, :h, :w].cpu().numpy()


def load_run(run_dir, device):
    """Rebuild the model of run_dir from config.json + best.pt."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "config.json").read_text())
    model = SAUNet(**cfg["model_kwargs"]).to(device)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    model.eval()
    return model


def save_png(arr: np.ndarray, path):
    """Save a [0, 1] map or a bool mask as an 8-bit PNG."""
    Image.fromarray((np.clip(arr.astype(np.float32), 0, 1) * 255).round().astype(np.uint8)).save(path)
