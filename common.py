"""Shared helpers: data loading and the Dice score."""
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "brain_mri_256.npz"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)
TYPES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def load(split: str):
    d = np.load(DATA_FILE)
    m = d["split"] == split
    return (d["img"][m].astype(np.float32), d["mask"][m].astype(bool),
            d["label"][m], d["pid"][m])


def dice(pred: np.ndarray, gt: np.ndarray) -> float:
    """Dice = 2|A∩B| / (|A|+|B|): 1 = perfect overlap, 0 = no overlap."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    denom = pred.sum() + gt.sum()
    return 1.0 if denom == 0 else 2.0 * (pred & gt).sum() / denom
