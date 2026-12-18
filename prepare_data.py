"""
Step 1: turn the Figshare brain tumour dataset (Cheng et al., 2015) into one tidy .npz file.

Each original .mat file holds one T1-weighted contrast-enhanced MRI slice (512x512),
the tumour mask drawn by radiologists, the tumour type and an anonymous patient ID.

Key decision: we split by PATIENT, not by slice. Slices from the same patient look
almost identical, so a random slice split would leak test patients into training and
give over-optimistic scores.
Run:  python prepare_data.py
"""
from pathlib import Path
import zipfile

import h5py
import numpy as np
import pandas as pd
from skimage.transform import resize

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = DATA / "brain_mri_256.npz"
SIZE = 256
TYPES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def read_mat(f) -> dict:
    with h5py.File(f, "r") as h:
        cj = h["cjdata"]
        img = np.array(cj["image"], dtype=np.float32).T
        mask = np.array(cj["tumorMask"], dtype=np.uint8).T
        label = int(np.array(cj["label"]).squeeze())
        pid = "".join(chr(c) for c in np.array(cj["PID"]).squeeze())
    return dict(img=img, mask=mask, label=label, pid=pid)


def normalise(img: np.ndarray) -> np.ndarray:
    """Scale intensities to 0..1 using robust percentiles (MRI has no fixed units)."""
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img - lo) / (hi - lo + 1e-6), 0, 1)


def main():
    zips = sorted(DATA.glob("brainTumorDataPublic_*.zip"))
    assert zips, "Download the Figshare zip parts into data/ first"
    imgs, masks, labels, pids = [], [], [], []
    for z in zips:
        with zipfile.ZipFile(z) as zf:
            for name in sorted(zf.namelist()):
                if not name.endswith(".mat"):
                    continue
                with zf.open(name) as fh:
                    d = read_mat(fh)
                imgs.append(resize(normalise(d["img"]), (SIZE, SIZE), anti_aliasing=True).astype(np.float16))
                masks.append(resize(d["mask"].astype(float), (SIZE, SIZE), order=0) > 0.5)
                labels.append(d["label"]); pids.append(d["pid"])
        print(f"{z.name}: total {len(imgs)} slices")

    pids = np.array(pids); labels = np.array(labels)
    # patient-level split 70 / 15 / 15, stratified by tumour type
    # (a plain random patient split left only 5 glioma slices in the test set)
    rng = np.random.default_rng(42)
    split_of = {}
    for t in TYPES:
        uniq = rng.permutation(np.unique(pids[labels == t]))
        n = len(uniq)
        n_tr, n_va = round(.70 * n), round(.15 * n)
        split_of.update({p: "train" for p in uniq[:n_tr]})
        split_of.update({p: "val" for p in uniq[n_tr:n_tr + n_va]})
        split_of.update({p: "test" for p in uniq[n_tr + n_va:]})
    split = np.array([split_of[p] for p in pids])

    np.savez_compressed(OUT, img=np.stack(imgs), mask=np.stack(masks),
                        label=labels, pid=pids, split=split)
    df = pd.DataFrame(dict(type=[TYPES[l] for l in labels], split=split, pid=pids))
    print(f"\nSaved {OUT}  ({len(df)} slices, {df.pid.nunique()} patients)")
    print(pd.crosstab(df.type, df.split, margins=True))
    tumour_frac = np.stack(masks).mean(axis=(1, 2))
    print(f"Tumour covers on average {100 * tumour_frac.mean():.1f}% of a slice "
          f"(min {100 * tumour_frac.min():.2f}%, max {100 * tumour_frac.max():.1f}%)")


if __name__ == "__main__":
    main()
