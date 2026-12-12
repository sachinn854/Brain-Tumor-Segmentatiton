# Final Code Changes — Loss Novelty + Run Records/Graphs

**Date:** final edit before the user's long Kaggle run.
**Files modified:** `src/losses/losses.py`, `src/configs/wasmamba_config.py`, `src/engine/train.py`, `requirements.txt`.
**Not committed/pushed yet** — user will be asked before commit/push.

---

## 1. Loss novelty — `PaperDiceCEBoundaryLoss`

**File:** `src/losses/losses.py` (new class after `PaperDiceCeLoss`).

```
L = CE + SoftDice + λ · BoundaryDice        λ = 0.1
```

- CE: unchanged (`nn.CrossEntropyLoss`).
- SoftDice: unchanged (`nDiceLoss` over softmax probabilities).
- **BoundaryDice (new):** fixed 3D Sobel kernels applied to `softmax(pred)` and `one_hot(target)`; soft Dice between edge magnitudes, **foreground classes only** (`1..num_classes-1`). Kernels are constants (created from `torch.tensor`, no gradients, no new dependency).
- `forward_with_components()` now returns **4 values**: `(total, ce, dice, boundary)` so logging uses one pass.

**Why this loss (from 20-epoch log):**
- CE fell to ~0.07 while Dice loss stayed ~0.55 → overlap/boundary is the bottleneck, not classification confidence.
- Edema HD95 still 11.9–15.6 voxels vs paper 4.72 → boundary term directly targets this.
- Frequency/class weighting was **rejected**: non-enhancing Dice is frozen at 0.0484 (likely a metric artifact), so class weights would be unstable and unhelpful.

**Config wiring:** `src/configs/wasmamba_config.py`
- import `PaperDiceCEBoundaryLoss` (keeping old class available)
- `criterion = PaperDiceCEBoundaryLoss(num_classes, boundary_weight=0.1)`

---

## 2. Per-run records + graphs (for the report)

**File:** `src/engine/train.py`

### New helpers
- `HISTORY_KEYS` + `_empty_history()` — canonical per-epoch record keys.
- `_save_run_records(history, checkpoint_dir)` — writes:
  - `history.json` — every epoch's train CE / Dice / boundary / mean Dice, val CE / Dice / boundary / mean Dice, per-class val Dice, per-class val HD95, epoch time.
  - `training_summary.png` — 2×2 plot: loss components, mean Dice, val Dice per class, val HD95 per class.
  - Uses matplotlib with `Agg` backend; if matplotlib is missing it saves JSON and prints a warning (does not crash).

### Other changes
- `run_config.json` written once at run start (all config values as strings).
- `validate()` now returns 6 values including `mean_boundary`.
- Training loop unpacks 4 loss components, accumulates boundary on device, logs it in tqdm and logger.
- `history` initialized empty, restored from `latest.pth` on resume, appended after every epoch, and **stored inside `latest.pth`** (`'history': history`) so records travel with the checkpoint.
- `latest.pth` is re-saved after validation with corrected `best_val_dice` (fixes the stale `0.0000` resume message from earlier runs).
- `best.pth` remains a pure `state_dict` (unchanged format, downloadable).

**Download from Kaggle:** `/kaggle/working/wasmamba_checkpoints/` now contains `latest.pth`, `best.pth`, `history.json`, `training_summary.png`, `run_config.json`, `splits.json`, `log/`.

**Requirement:** `matplotlib` added to `requirements.txt`.

---

## 3. Verification actually run (local, light only)

| Check | Result |
| :--- | :--- |
| `py_compile` on `losses.py`, `config.py`, `train.py` | PASS |
| Loss value identity: `total == ce + dice + 0.1*boundary` on 2 synthetic shapes | PASS |
| Loss finite + backward gradient finite (CPU, small tensors) | PASS |
| `_save_run_records` on synthetic 3-epoch history → `history.json` + `training_summary.png` created | PASS |
| No full-model forward/backward run locally (user machine is not capable) | Not run |

---

## 4. What changed vs. earlier plan

- Earlier plan said "Weighted-Dice + Boundary". **Weighted-Dice was dropped** after evidence from the 20-epoch log; only the boundary term was added. This keeps the paper's CE+Dice math intact and avoids instability from rare-class weights.
- Everything else from the architecture change (SpectralSE) is untouched and already on GitHub from the previous commit.

---

## 5. Status

Code implemented locally. **No training started. No checkpoints touched. Not committed/pushed yet.** Next action: user approval → commit + push to `main` → Kaggle run.
