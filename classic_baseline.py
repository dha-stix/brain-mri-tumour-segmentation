"""
Step 2: classic (non-deep-learning) tumour segmentation, two flavours.

A) Fully automatic: "the tumour is the brightest blob inside the brain".
   Contrast-enhanced T1 tumours often light up, so:
   brain mask (Otsu + fill + erode away the skull) -> multi-Otsu (3 classes) inside the brain
   -> brightest class -> keep the largest connected blob.

B) Semi-automatic, seeded region growing: a human clicks ONE point inside the tumour,
   and we grow a region of similar intensity from that click (flood fill with a tolerance).
   We simulate the click with the most "inside" point of the true mask.
   The tolerance is tuned on the TRAIN set only.

Run:  python classic_baseline.py
"""
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, morphology, measure, segmentation

from common import load, dice, RESULTS, TYPES


def brain_mask(img):
    m = img > filters.threshold_otsu(img)
    m = ndi.binary_fill_holes(morphology.binary_closing(m, morphology.disk(5)))
    lbl = measure.label(m)
    if lbl.max() == 0:
        return m
    m = lbl == np.argmax(np.bincount(lbl.ravel())[1:]) + 1
    return morphology.binary_erosion(m, morphology.disk(12))   # strip the bright skull/scalp rim


def automatic(img):
    sm = filters.gaussian(img, 1.5)
    brain = brain_mask(sm)
    if brain.sum() < 100:
        return np.zeros_like(brain)
    t = filters.threshold_multiotsu(sm[brain], classes=3)
    bright = (sm > t[-1]) & brain
    bright = morphology.binary_opening(bright, morphology.disk(2))
    lbl = measure.label(bright)
    if lbl.max() == 0:
        return bright
    biggest = max(measure.regionprops(lbl), key=lambda r: r.area).label
    return ndi.binary_fill_holes(lbl == biggest)


def click_point(gt):
    """Simulated radiologist click: the pixel deepest inside the true tumour."""
    d = ndi.distance_transform_edt(gt)
    return np.unravel_index(np.argmax(d), d.shape)


def region_grow(img, seed, tol):
    sm = filters.gaussian(img, 1.5)
    seed_val = sm[max(seed[0] - 2, 0):seed[0] + 3, max(seed[1] - 2, 0):seed[1] + 3].mean()
    m = np.abs(sm - seed_val) <= tol            # pixels with intensity similar to the click...
    lbl = measure.label(m)
    m = lbl == lbl[seed]                        # ...that are CONNECTED to the click
    m = morphology.binary_opening(m, morphology.disk(2))
    m = ndi.binary_fill_holes(m)
    lbl = measure.label(m)
    return lbl == lbl[seed] if lbl[seed] else m


def tune_tolerance(imgs, masks, grid=(0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.20)):
    scores = {t: np.mean([dice(region_grow(i, click_point(g), t), g) for i, g in zip(imgs, masks)]) for t in grid}
    for t, s in scores.items():
        print(f"  tolerance {t:.2f}: train Dice {s:.3f}")
    return max(scores, key=scores.get), scores


def main():
    xtr, ytr, _, _ = load("train")
    idx = np.random.default_rng(0).choice(len(xtr), 300, replace=False)
    print("Tuning region-growing tolerance on 300 TRAIN slices ...")
    tol, _ = tune_tolerance(xtr[idx], ytr[idx])
    print(f"-> chosen tolerance {tol}")

    x, y, lab, pid = load("test")
    rows = []
    for i in range(len(x)):
        rows.append(dict(idx=i, type=TYPES[lab[i]], pid=pid[i],
                         dice_auto=dice(automatic(x[i]), y[i]),
                         dice_seeded=dice(region_grow(x[i], click_point(y[i]), tol), y[i])))
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "classic_test_dice.csv", index=False)
    np.save(RESULTS / "classic_tolerance.npy", tol)
    print("\nTEST mean Dice by tumour type:")
    print(df.groupby("type")[["dice_auto", "dice_seeded"]].mean().round(3))
    print(df[["dice_auto", "dice_seeded"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
