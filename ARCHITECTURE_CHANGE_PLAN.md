# Contribution Plan — Phase 1: Architectural Change (Discussion Only)

**Status:** Plan / discussion — **no code changed yet**. Decision pending.
**Current base:** WAS-Mamba on BraTS 2021, `main` branch (pushed to GitHub), 100-epoch baseline: Val Mean Dice `0.6475`, ET `0.7565`, Edema `0.6773`, Non-enh `0.5085`.

---

## 1. Goal

Add a **small, defensible architectural novelty** to the current WAS-Mamba block, then (in a later phase) a custom loss. Target: better Dice + lower HD95 than the baseline. **No guarantee of improvement** — every change is an experiment and must be ablated.

---

## 2. Exactly where the change goes

Current `WSSM.forward` (conceptually):

```
x ── in_proj ── split(x, z)
x ── FFT branch ── out1
x ── Mamba 4-view scan ── y1,y2,y3,y4
out1 + yi → Conv2d → sum → catconv → y
y = y * SiLU(z) → out_proj → output
```

**Proposed insertion — after `catconv`, before the `z` gate:**

```
y = catconv(out2)
y = y * SpectralSE(y)      ← NEW (small channel-attention gate)
y = y * SiLU(z)
out = out_proj(y)
```

`SpectralSE` (lightweight squeeze-excitation):

```
AdaptiveAvgPool3d(1)          # (B, C, 1, 1, 1)
→ Conv3d(C, C//r, 1)          # r = 4 (start here)
→ ReLU
→ Conv3d(C//r, C, 1)
→ Sigmoid                     # (B, C, 1, 1, 1)
→ multiply with y
```

`C = d_inner` (e.g. 192, 384, 768 depending on stage).

---

## 3. Why this specific change

| Reason | Detail |
| :--- | :--- |
| **Preserves the paper's core** | FFT branch and 4-view windowed Mamba scan stay mathematically untouched — only the fusion output is refined. |
| **Shapes unchanged** | Input/output of WSSM remain `(B, D, H, W, C)`. No change to PatchEmbed/Merge/Expand or decoder. |
| **Tiny parameter cost** | Two 1×1×1 convs per WSSM block (8 blocks) — negligible vs. the model's size. |
| **Targets current weakness** | The gate lets the network re-weight channels coming from the FFT+Mamba fusion — useful when Non-enhancing/Edema signals are weak. |
| **Reportable novelty** | Can be named e.g. *Spectral-Spatial Channel Refinement (SSCR)* — a data-independent add-on to WAS-Mamba. |

---

## 4. Alternatives considered and why NOT chosen (for now)

| Option | Why rejected for Phase 1 |
| :--- | :--- |
| Change `finconv`/`fftconv` from `3×3×3` to paper's `1×1×1` | Changes weight shapes, checkpoint incompatible, and may *reduce* accuracy — not a safe first experiment. |
| Increase depths `[1,1,1,1]` → `[2,2,2,2]` | Behavior + VRAM + time change; confounds comparison. |
| Add skip from FFT branch directly to output | Similar to existing block residual; redundant. |
| Replace Mamba with attention | Violates "preserve architecture" and likely slower. |

---

## 5. Checkpoint compatibility — important

`SpectralSE` adds **new state_dict keys**, so:

- `model.load_state_dict(old_checkpoint)` with `strict=True` → **will fail**.
- Options:
  1. **Fresh run** in a new checkpoint directory (cleanest for ablation).
  2. **Warm-start** with `strict=False` — loads all old weights, randomly initializes only SE weights. Then epoch 1 already starts from the 100-epoch model.

Recommendation: use option 2 for the architecture-only run to save time, but record it clearly in the report. Keep baseline checkpoint untouched.

---

## 6. Verification plan (before any training)

1. `python -m py_compile src/models/wasmamba.py`
2. Synthetic forward: random `(1,4,64,64,64)` (or 128³ on GPU) → check output shape `(1,4,D,H,W)` and all finite.
3. Check new keys exist in `state_dict`; confirm all *old* keys still present.
4. `strict=False` load of `best.pth` → no missing keys except SE ones.
5. Backward pass on a small batch → gradients finite everywhere, SE weights receive gradients.
6. Confirm FFT and `selective_scan` code text unchanged (diff check).

---

## 7. Ablation plan (after approval)

| Run | Change | Checkpoint dir | Compare against |
| :--- | :--- | :--- | :--- |
| Baseline (already done) | none | existing `best.pth` | — |
| **A — SE only** | SpectralSE | `/kaggle/working/exp_se` | baseline |
| B — loss only (Phase 2) | custom loss | `/kaggle/working/exp_loss` | baseline |
| C — SE + loss | both | `/kaggle/working/exp_both` | A and B |

- Same data split, seed, `--max_train_cases 250`, epochs, and scheduler.
- Compare Val Dice (3 classes), mean Dice, HD95. Also compare training time to ensure SE didn't slow it materially.

---

## 8. Pre-flight warning (target environment)

Target is **PyTorch 2.0.1 + CUDA 11.8**. Current code uses `torch.amp.autocast(device_type="cuda", enabled=False)` in `WSSM.forward`. If `torch.amp` is unavailable in 2.0.1, the first forward will raise `AttributeError`. Fix (if needed): use `torch.autocast(device_type="cuda", enabled=False)` — same behavior. Check this with a 1-case smoke run before any long training.

---

## 9. Phase 2 (later — not part of this decision)

Custom loss idea for later:

```
L = CE + Weighted-Dice + λ · Boundary-Loss
```

- Weighted-Dice: inverse-frequency class weights → target weak Non-enhancing class.
- Boundary term: 3D Sobel edges of softmax prediction vs GT one-hot → target HD95 (Edema 13.42).
- λ starts at 0.1, tune by ablation.

We will **discuss and decide Phase 2 only after Phase 1 results**.

---

## 10. Decision

- Architectural change chosen: **SpectralSE gate** (Phase 1).
- r = **4**.
- Warm-start via `strict=False` is possible; fresh training still to be decided by the user before any run.

---

## 11. Implementation Log (what was actually done)

**File modified: `src/models/wasmamba.py` only.**

### Change 1 — `WSSM.__init__` (after `catconv`)
Added:
```python
self.spectral_se = nn.Sequential(
    nn.AdaptiveAvgPool3d(1),
    nn.Conv3d(self.d_inner, self.d_inner // 4, 1),
    nn.ReLU(inplace=True),
    nn.Conv3d(self.d_inner // 4, self.d_inner, 1),
    nn.Sigmoid(),
)
```

### Change 2 — `WSSM.forward` (after `catconv`, before `z` gate)
Changed:
```python
y = self.catconv(out2)
y = y * self.spectral_se(y)     # NEW
z = self.resproj(z).permute(0, 4, 1, 2, 3)
y = y * F.silu(z)
```

Nothing else in the file changed. FFT branch, 4-view windowed Mamba scan, `selective_scan_fn`, Unfold/Fold cache, shapes, dims and depths are untouched.

### Git diff
```
@@ -232,6 +232,15 @@ class WSSM(nn.Module):
+        self.spectral_se = nn.Sequential(...)

@@ -527,6 +536,7 @@ class WSSM(nn.Module):
         y = self.catconv(out2)
+        y = y * self.spectral_se(y)
```

### Verification performed (local, CPU, light only)
| Check | Result |
| :--- | :--- |
| `python -m py_compile src/models/wasmamba.py` | **PASS** |
| WSSM unit: `spectral_se` keys present (4 per block) | **PASS** |
| WSSM `forward_core` on small `(1,32,8,8,8)` tensor → output shape `(1,32,8,8,8)` | **PASS** |
| Full model `state_dict` has **32** SE keys (8 WSSM blocks × 4) | **PASS** |
| `load_state_dict(old_state_dict, strict=False)` → missing keys = exactly the 32 SE keys, unexpected = 0 | **PASS** |

### Verification NOT performed locally (by user instruction — machine cannot run it)
- Full-model forward / backward at 128³ (heavy; attempted once, interrupted immediately on user's objection — no files affected).
- SE weight gradients, finite output at full resolution.
- Any training run.

These must be done on the workstation/Kaggle GPU as the smoke test before a full run.

### Pre-flight still pending
- `torch.amp.autocast` → `torch.autocast` fallback if PyTorch 2.0.1 raises `AttributeError`.

### Status
**Code implemented. No training started. No checkpoints touched. Not committed/pushed (user has not asked).**
