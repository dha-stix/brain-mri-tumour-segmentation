"""
Step 4: compare classic vs U-Net on the TEST patients and make the figures.
Run after classic_baseline.py and train_unet.py:  python compare.py
"""
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from skimage import measure

from common import load, dice, RESULTS, TYPES
from train_unet import UNet, predict, DEVICE
from classic_baseline import automatic, region_grow, click_point


def outline(ax, mask, color, lw=1.5, ls="-"):
    for c in measure.find_contours(mask.astype(float), 0.5):
        ax.plot(c[:, 1], c[:, 0], color=color, lw=lw, ls=ls)


def main():
    x, y, lab, pid = load("test")
    model = UNet().to(DEVICE)
    model.load_state_dict(torch.load(RESULTS / "unet_best.pt", map_location=DEVICE))
    prob = predict(model, x)
    pred = prob > 0.5
    tol = float(np.load(RESULTS / "classic_tolerance.npy"))

    df = pd.read_csv(RESULTS / "classic_test_dice.csv")
    df["dice_unet"] = [dice(p, g) for p, g in zip(pred, y)]
    df["tumour_area_px"] = y.sum((1, 2))
    df.to_csv(RESULTS / "test_dice_all_methods.csv", index=False)

    long = df.melt(id_vars=["type", "tumour_area_px", "pid"], value_vars=["dice_auto", "dice_seeded", "dice_unet"],
                   var_name="method", value_name="Dice")
    names = {"dice_auto": "Classic automatic\n(brightest blob)", "dice_seeded": "Classic + 1 human click\n(region growing)",
             "dice_unet": "U-Net\n(fully automatic)"}
    long["method"] = long.method.map(names)

    table = df.groupby("type")[["dice_auto", "dice_seeded", "dice_unet"]].agg(["mean", "median"]).round(3)
    overall = df[["dice_auto", "dice_seeded", "dice_unet"]].agg(["mean", "median"]).round(3)
    per_patient = df.groupby("pid")[["dice_auto", "dice_seeded", "dice_unet"]].mean().mean().round(3)
    txt = (f"TEST set: {len(df)} slices from {df.pid.nunique()} patients\n\n"
           f"Mean / median Dice by tumour type:\n{table}\n\nOverall:\n{overall}\n\n"
           f"Mean of per-patient Dice:\n{per_patient}\n\n"
           f"U-Net slices with Dice < 0.1 (essentially missed): {(df.dice_unet < 0.1).sum()} "
           f"({100 * (df.dice_unet < 0.1).mean():.0f}%)\n")
    (RESULTS / "comparison.txt").write_text(txt)
    print(txt)

    sns.set_theme(style="whitegrid")
    # 1) box plots by method and tumour type
    fig, ax = plt.subplots(1, 2, figsize=(17, 5.5), gridspec_kw=dict(width_ratios=[1.3, 1]))
    sns.boxplot(data=long, x="type", y="Dice", hue="method", ax=ax[0], fliersize=2)
    ax[0].set(title="Dice per test slice, by tumour type", xlabel=""); ax[0].legend(loc="lower left", fontsize=9)
    sns.scatterplot(data=df, x="tumour_area_px", y="dice_unet", hue="type", ax=ax[1], alpha=.7)
    ax[1].set(xscale="log", xlabel="true tumour area (pixels, log scale)", ylabel="U-Net Dice",
              title="Does the U-Net struggle with small tumours?")
    plt.tight_layout(); plt.savefig(RESULTS / "dice_comparison.png", dpi=110); plt.close()

    # 2) visual examples: best, median and worst U-Net cases per type
    picks = []
    for t in TYPES.values():
        s = df[df.type == t].sort_values("dice_unet")
        picks += [(t, "worst", s.idx.iloc[0]), (t, "median", s.idx.iloc[len(s) // 2]), (t, "best", s.idx.iloc[-1])]
    fig, ax = plt.subplots(3, 3, figsize=(14, 14.5))
    for a, (t, kind, i) in zip(ax.ravel(), picks):
        a.imshow(x[i], cmap="gray")
        outline(a, y[i], "lime", 2)
        outline(a, pred[i], "red", 1.5)
        outline(a, region_grow(x[i], click_point(y[i]), tol), "yellow", 1.2, "--")
        a.set_title(f"{t} - {kind} U-Net case\nDice: U-Net {df.dice_unet[i]:.2f} | click+grow {df.dice_seeded[i]:.2f}", fontsize=11)
        a.axis("off")
    fig.suptitle("green = radiologist mask   red = U-Net   yellow dashed = classic region growing from one click", fontsize=13)
    plt.tight_layout(); plt.savefig(RESULTS / "examples.png", dpi=95); plt.close()

    # 3) one slice through the whole classic pipeline vs U-Net
    i = int(df.sort_values("dice_unet").idx.iloc[len(df) // 2])
    fig, ax = plt.subplots(1, 4, figsize=(18, 4.8))
    ax[0].imshow(x[i], cmap="gray"); ax[0].set_title("MRI slice (T1, contrast)")
    ax[1].imshow(x[i], cmap="gray"); outline(ax[1], automatic(x[i]), "orange", 2); outline(ax[1], y[i], "lime", 1.5)
    ax[1].set_title(f"Classic automatic, Dice {df.dice_auto[i]:.2f}")
    cy, cx = click_point(y[i])
    ax[2].imshow(x[i], cmap="gray"); outline(ax[2], region_grow(x[i], (cy, cx), tol), "yellow", 2)
    outline(ax[2], y[i], "lime", 1.5); ax[2].plot(cx, cy, "c+", ms=14, mew=2)
    ax[2].set_title(f"Region growing from click (+), Dice {df.dice_seeded[i]:.2f}")
    ax[3].imshow(prob[i], cmap="magma", vmin=0, vmax=1); outline(ax[3], y[i], "lime", 1.5)
    ax[3].set_title(f"U-Net probability map, Dice {df.dice_unet[i]:.2f}")
    for a in ax: a.axis("off")
    plt.tight_layout(); plt.savefig(RESULTS / "method_walkthrough.png", dpi=100); plt.close()

    log = pd.read_csv(RESULTS / "unet_training_log.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(log.epoch, log.val_dice, "o-", label="val Dice"); ax2 = ax.twinx()
    ax2.plot(log.epoch, log.train_loss, "s--", color="grey", label="train loss")
    ax.set(xlabel="epoch", ylabel="validation Dice", title="U-Net training"); ax2.set_ylabel("train loss")
    fig.legend(loc="center right"); plt.tight_layout(); plt.savefig(RESULTS / "training_curve.png", dpi=100); plt.close()


if __name__ == "__main__":
    main()
