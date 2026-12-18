# Brain Tumour Segmentation on MRI: Classic vs U-Net

Outlining brain tumours on MRI slices, comparing **classic image processing** with a **U-Net** trained from scratch.

**Skills shown:** MRI data handling, patient-level data splitting, thresholding and region growing, U-Net in PyTorch, Dice loss, Dice evaluation, failure analysis by tumour type and size.

![walkthrough](results/method_walkthrough.png)

## Problem
Before surgery or radiotherapy, the tumour has to be outlined slice by slice. Doing this by hand is slow, and different experts draw it differently. How far can classic methods get, and what does deep learning add?

## Data
[Figshare brain tumour dataset](https://figshare.com/articles/dataset/brain_tumor_dataset/1512427) (Cheng et al., 2015): T1-weighted contrast-enhanced MRI slices with tumour masks drawn by radiologists. I used the first 2 of its 4 parts: **1,532 slices from 163 patients** (meningioma, glioma, pituitary tumour), resized to 256×256.

**The split is by patient** (70/15/15, stratified by tumour type), not by slice. Neighbouring slices from one patient look almost the same. If they ended up in both train and test, the model would be tested on patients it had already seen, and the score would be inflated.

## Methods
1. **Classic, fully automatic:** brain mask (Otsu, fill holes, erode away the skull), then multi-Otsu inside the brain, then take the brightest class and keep its biggest blob. The assumption is that contrast-enhanced tumours are the brightest thing in the brain.
2. **Classic, semi-automatic (region growing):** a human clicks once inside the tumour, and the region grows to connected pixels of similar intensity. The click is simulated as the innermost point of the true mask. The intensity tolerance (0.12) was tuned on **train** slices only.
3. **U-Net** (≈1.9 M parameters, trained from scratch for 30 epochs on an Apple M1 GPU):
   - loss = binary cross-entropy + **Dice loss**, because the tumour is only ~1.5% of each slice
   - augmentation: flips and brightness/contrast changes, to mimic scanner differences
   - the model with the best validation Dice was kept

Metric: **Dice** = 2·|overlap| / (|prediction| + |truth|). 1 = perfect, 0 = no overlap.

## Results (test set: 236 slices, unseen patients)
| Method | Meningioma | Glioma | Pituitary | **All (mean)** | All (median) |
|---|---|---|---|---|---|
| Classic automatic (brightest blob) | 0.39 | 0.16 | 0.07 | **0.23** | 0.00 |
| Classic + 1 human click (region growing) | 0.69 | 0.32 | 0.50 | **0.56** | 0.67 |
| **U-Net (fully automatic)** | **0.84** | **0.61** | **0.85** | **0.80** | **0.90** |

Test set: 236 slices from 26 unseen patients (mean Dice per tumour type). The mean of per-patient Dice is very similar (U-Net 0.82). The U-Net essentially missed the tumour (Dice < 0.1) on 11 slices (5%).

![dice](results/dice_comparison.png)
![examples](results/examples.png)

## What I learned
1. **Classic "brightest blob" fails most of the time** (median Dice 0.00). In contrast-enhanced MRI, plenty of normal structures are as bright as the tumour: fat, blood vessels, the scalp. Brightness alone isn't enough information.
2. **One human click helps a lot (0.23 → 0.56), but region growing leaks.** When the tumour's intensity is close to normal brain, the region floods into healthy tissue (yellow outlines covering half the brain in `examples.png`). A single global tolerance can't suit every tumour.
3. **The U-Net learned context, not just intensity:** shape, location and texture. It reaches a median Dice of 0.90 **without any human input**.
4. **Its weak spot is glioma, not small tumours.** I expected small tumours to be hardest, but U-Net Dice barely depends on tumour size (Spearman ρ = 0.10, p = 0.14), and small pituitary tumours are segmented well (0.85). Gliomas score lowest (0.61). They are irregular, often have a dark core with an enhancing rim, and they are the rarest class in training (134 of 1,069 slices). More glioma data or class-balanced sampling would be the next step.
5. **When it fails, it fails confidently.** In the worst pituitary case, the U-Net outlined a bright structure *next to* the tumour. This is why such tools assist radiologists rather than replace them.
6. **Data handling matters as much as the model.** A random patient split first left only 5 glioma slices in the test set. Stratifying the patient split by tumour type fixed that.

**Limitations:** single 2D slices (no 3D context), only half of the dataset used, one random split (no cross-validation), and the "click" in region growing is simulated from the true mask, which is optimistic for the classic method.

## Run it
Needs Python 3.12. Tested on macOS (Apple M1); uses an Apple or NVIDIA GPU automatically if present, otherwise the CPU.
```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python download_data.py            # public data into data/ (checksummed, resumable)
python prepare_data.py       # ~1 min: .mat files -> data/brain_mri_256.npz, patient-level split
python classic_baseline.py   # ~1 min: classic methods, tolerance tuned on train
python train_unet.py         # ~25 min on an Apple M1 GPU
python compare.py            # test-set comparison + figures
```
Re-running on the same machine reproduces the numbers above exactly.

---
*A learning project, not a diagnostic tool.*
