# TRAINING_PERFORMANCE_AUDIT — WAS-Mamba BraTS 3D

**Date:** 2026-05-11  
**Scope:** Full codebase read — no code was modified, no benchmark was run (per instructions).  
**Context:** 1 epoch = 1,000 train + 62 val cases = 6,497 s (~1 h 48 m) → **~6.5 s / step** (batch = 1). The model `depths = [1,1,1,1]` / `depths_decoder = [1,1,1,1]` is the smallest WAS-Mamba variant; this step time is abnormally high and points to system-level stalls rather than raw model size.

---

## 1. Executive Summary

The 6.5 s/step cost is **not dominated by one bug**. It is the sum of (a) a data-loading / augmentation pipeline that can starve the GPU, (b) a training loop that forces a CPU-GPU synchronization on **every** step, (c) duplicated work that doubles loss/softmax cost every step, and (d) a model forward that rebuilds CUDA modules and heap-allocates on every micro-batch.

No single fix will make training 10× faster without verification. The most probable first-order limiter is **GPU starvation due to the augmentation/DataLoader path** — the GPU sits idle while 4 NumPy/SciPy workers on the CPU do `scipy.ndimage.rotate/zoom/gaussian_filter` per volume (a workload that is orders of magnitude heavier than any single CUDA kernel in a depth-1 WAS-Mamba block). The second-order limiter is **forced synchronization** (`.item()`, `.cpu()`, `.numpy()`) every step, which breaks CUDA async overlap and hides the starvation from profilers.

Gradient-checkpointing (`use_checkpoint=True`) and `batch_size=1` with `BatchNorm3d` add a real but smaller, intentional overhead; they trade speed for VRAM and should be treated separately from bugs.

---

## 2. Methodology

- Read in full: `src/models/wasmamba.py:1-784`, `src/engine/train.py:1-486`, `src/data/brats_dataset.py:1-211`, `src/data/augmentation.py:1-210`, `src/data/prepare_brats.py:1-57`, `src/losses/losses.py:1-166`, `src/configs/wasmamba_config.py:1-151`, `src/utils/train_utils.py:1-235`, `src/utils/metrics.py:1-120`, `requirements.txt`.
- Traced execution `main() → make_splits → DataLoader → BratsDataset.__getitem__ → BraTSAugmentor → WASMamba/WSSM.forward → PaperDiceCeLoss → optimizer → validate → checkpoint`.
- Classified each slow-path as **Confirmed** (a static code defect whose cost is certain) or **Potential / needs profiler** (cost depends on machine — CPU core count, disk cache, GPU model). No speedup numbers are invented; impact is qualitative unless trivially derivable from the code (e.g., "run twice → 2×").
- No file was edited; no training or profiling job was launched.

---

## 3. Findings — Bugs and Performance Issues

### 3.1 Severity Key

| Level | Meaning |
|-------|---------|
| **Critical** | High confidence, large share of the 6.5 s/step |
| **High** | Either a certain bug with moderate cost, or a likely large cost that needs profiling to confirm magnitude |
| **Medium** | Measurable waste that matters at 1,000 steps/epoch |
| **Low** | Correctness / style / VRAM, not a time limiter at 1 epoch |

### 3.2 Model Architecture & Forward Pass

#### [C-1] `WSSM.forward_corev0` rebuilds `Unfold`/`Fold` modules on **every** forward — **Confirmed / Critical**

- **Location:** `src/models/wasmamba.py:401-402`
  ```python
  self.patchconv = torch.nn.Unfold(kernel_size=(1, window), stride=(1, window)).to(x.device)
  self.unpatchconv = torch.nn.Fold(output_size=(1, D * H * W), kernel_size=(1, window), stride=(1, window)).to(x.device)
  ```
- **Why it slows training:** Two new `nn.Module` objects are heap-allocated and `to(x.device)` is called per `WSSM` invocation. `VSSM` contains ~8 `WSSM` blocks, each invoked once per forward + once per backward (when `use_checkpoint=True`, the forward is *re-run* during backward) → 16 allocations + 16 device transfers per training step. Allocation + `to()` is not free and defeats module caching. It also mutates `self` during forward, which violates `nn.Module` assumptions and breaks `torch.compile` / `state_dict` hygiene.
- **Expected impact:** Direct overhead plus extra Python/GPU allocator churn; compounds with checkpointing (see §3.5).
- **Fix stance:** Pre-create (or lazily cache keyed by `(window, D, H, W, device)`) in `__init__` or at first forward. **Does not change mathematics.**

#### [H-1] Windowed scan does 4× `Conv2d` via repeated `reshape(B*D, C, H, W)` — **Confirmed / Medium**

- **Location:** `src/models/wasmamba.py:500-514`
  ```python
  y1 = self.y1conv(y1_in.reshape(B_y * D_y, C_y, H_y, W_y)).reshape(...)
  y2 = ...  # same pattern ×4
  ```
- **Why it slows training:** At each `WSSM`, `out1` (FFT branch output) is concatenated with each of `y1…y4` separately, then folded into `B*D` as a batch of 2-D maps. Four separate `Conv2d+BN+SiLU` passes launch four kernels and allocate four temporaries. Semantically the four groups are independent, so grouping / stacking the operation would halve kernel-launch overhead and improve arithmetic intensity. As written it is also `reshape` → `Conv2d` → `reshape` thrash.
- **Note:** Mathematically correct; optimization is a fusion, **no behavior change** if implemented with care.

#### [H-2] FFT branch processes `d_inner` channels at the native encoder resolution — **Confirmed / High (architectural, not a bug)**

- **Location:** `src/models/wasmamba.py:475-493` (post-fix block) + `src/models/wasmamba.py:256-263` (`self.finconv`, `self.fftconv`)
- **Why it matters:** Each `WSSM` performs `fftn( D×H×W ) → Conv3d (depthwise) on real+imag → ifftn`. Encoder stages at input `128³ → 64³` (after patch embed) still hold `D*H*W ≈ 262k` voxels × `d_inner` channels. For 8 blocks that is 16 FFTs + 16 IFFTs per forward *plus* the backward FFTs. FFT is not cheap at `64³` / `32³`. This is **by design** (paper §III-E), so do not remove — but it is a real term in the profile and explains why WAS-Mamba is inherently slower than a plain U-Net at the same resolution.
- **Fix stance:** Do not change numerics. If later needed, narrow optimization to keeping FFT in FP32 (already done) and avoiding extra copies (the 2026-05-11 fix does this correctly with `freq.real / freq.imag` + bias correction).

#### [M-1] Repeated `permute` / `contiguous` / `view` churn — **Confirmed / Low-Medium**

- **Locations:** `src/models/wasmamba.py:473` (`permute(0,4,1,2,3).contiguous()`), `:417-422`, `:431-447`, `:500+` reshapes.
- **Why it slows training:** Each `contiguous()` may copy. At batch=1 the copy cost is small vs. FFT/selective-scan, but over 8 blocks × ~1k steps the copies add allocator pressure. Marking as low-medium because correctness requires a contiguous layout for `Fold`/`Conv` downstream; some copies are necessary.

### 3.3 Training Loop — Duplicate Work and Synchronization

#### [C-2] Loss is computed **twice** per step — **Confirmed / High**

- **Location:** `src/engine/train.py:395-405`
  ```python
  loss = criterion(output, label)          # CE + Dice, includes softmax
  loss.backward()
  with torch.no_grad():
      ce_val = criterion.celoss(output, label.long()).item()
      dice_val = criterion.diceloss(output, label, softmax=True).item()
  ```
- **Why it slows training:** `PaperDiceCeLoss.forward:146-148` already runs `CrossEntropyLoss` (which itself runs `log_softmax`) and `nDiceLoss(softmax=True)` (which runs `softmax`). The three lines in the `no_grad` block re-run both sub-losses *again* on the same logits solely for logging. That is ~2× `log_softmax` + `softmax` + Dice reductions per step. `nDiceLoss` itself is O(`B*C*voxels`) and re-one-hots the target each call (see C-5). Net effect is redundant compute + redundant memory traffic for the Dice one-hot.
- **Fix stance:** Make `PaperDiceCeLoss` return `(loss, ce, dice)` or cache `softmax(output)` once and reuse. **No behavior change.**

#### [C-3] Per-step train Dice forces a **GPU → CPU sync every iteration** — **Confirmed / Critical**

- **Location:** `src/engine/train.py:413-420`
  ```python
  pred = torch.argmax(torch.softmax(output, dim=1), dim=1).cpu().numpy()
  gt = label.cpu().numpy()
  for c in range(1, cfg.num_classes):
      d = _dice_score(pred == c, gt == c)
  ```
- **Why it slows training:** `output` lives on CUDA. `softmax` + `argmax` on GPU is cheap, but `.cpu()` enqueues a device-to-host copy and the subsequent `.numpy()` forces a `cudaDeviceSynchronize`. This blocks the next `DataLoader` + CUDA kernel overlap for **every one of 1,000 steps**. The NumPy loop (`_dice_score`, `src/engine/train.py:100-116`) then runs on the CPU for 3 classes over `4×128³` voxels — extra cost that is not needed for correctness. The `pbar.set_postfix` on `:422-427` just logs the already-computed stall-inducing value.
- **Impact:** In PyTorch, per-step sync is one of the most common reasons a GPU appears 30-70% idle while the wall-clock per step stays high. At 1k syncs/epoch this is a confirmed limiter.
- **Fix stance:** Either (a) compute train dice GPU-side without `.cpu().numpy()` (vectorized, stays async) or (b) log it every `print_interval` / every N steps or off by default. This **does not change the gradient**.

#### [C-4] Three `.item()` calls per step — **Confirmed / Medium** (sync)

- **Location:** `src/engine/train.py:407-409` + `src/engine/train.py:395-405`
  ```python
  ce_val = ... .item()
  dice_val = ... .item()
  loss.item()
  ```
  plus `pbar.set_postfix({'loss': f'{loss.item():.4f}', ...})` implicitly calls `loss.item()` again if not cached (here cached, but still the `ce`/`dice` items already sync).
- **Why it slows training:** Each `.item()` copies a single scalar GPU→CPU and synchronizes the stream (same mechanism as C-3). Three per step × 1k steps = 3k syncs/epoch.
- **Fix stance:** Keep async logging (e.g., stack scalar tensors and `.mean()` at epoch end on GPU, single `.item()` after `validate()`). **No behavior change.**

#### [M-2] `optimizer.zero_grad()` without `set_to_none=True` — **Confirmed / Low**

- **Location:** `src/engine/train.py:394`
- **Why it matters (minor):** `zero_grad()` writes zeros over every `grad` buffer. `set_to_none=True` releases the buffer for the allocator and lets the next backward reuse without a memset. Saves a small memory-bandwidth blip per step. Not a limiter at 6.5 s/step, but worth noting.

#### [M-3] Scheduler step is correct, checkpoint `torch.save` every epoch is correct — **No issue**

- **Location:** `src/engine/train.py:435`, `:445-451`
- Validated: `PolyLR` via `LambdaLR: (1 - epoch/epochs)**0.9` (`src/utils/train_utils.py:232`) matches nnFormer deferral; per-epoch `scheduler.step()` is right. Per-epoch `torch.save` cost is amortized (~1 save / 6,497 s) and correctly uses `latest.pth` for resume (`:358-367`).

### 3.4 Data Loading and Augmentation — Likely Primary Bottleneck

#### [C-5] `nDiceLoss` one-hots the target with a Python loop and repeated allocations — **Confirmed / Medium-High**

- **Location:** `src/losses/losses.py:59-65`, `:77-90`
  ```python
  def _one_hot_encoder(self, input_tensor):
      for i in range(self.n_classes):
          temp_prob = input_tensor == i
          tensor_list.append(temp_prob.unsqueeze(1))
      return torch.cat(tensor_list, dim=1).float()
  ```
  Called *twice* per step (once in the real loss, once in the logging loss — C-2), and once per validation sample. Each call allocates 4 boolean masks over `4×128³ ≈ 8.4 M` voxels, concats, and casts to float — ~32 MB of throwaway memory per call.
- **Why it slows training:** Allocation + comparison + cat per step competes with the allocator pressure noted in §3.2. Functionally correct; just wasteful.
- **Fix stance:** Replace with `F.one_hot(target, num_classes)` or a batched vectorized equivalent. **No behavior change** (watch `dtype`/`device`).

#### [C-6] `BratsDataset._load_case` does full-volume `nib.load().get_fdata()` on every `__getitem__` — **Confirmed / High**

- **Location:** `src/data/brats_dataset.py:184-195`
  ```python
  vol = nib.load(_find_volume(case_dir, suffix)).get_fdata().astype(np.float32)
  ```
  ×4 modalities + `seg` = 5 `get_fdata()` per sample. Typical BraTS case `240×240×155` float64 on disk → `get_fdata()` promotes to float64 numpy, then `.astype(np.float32)` copies. Each sample touches ~5× ~35-50 MB before cropping.
- **Why it slows training:** 1,000 samples × 5 vols = ~250 GB of decompressed I/O per epoch if not filesystem-cached; even with OS cache, the per-sample `nibabel` inflate + cast + `_zscore_normalize` (`:83-94`) + stacking (`:190`) is a CPU-heavy preamble done for every epoch. Second+ epochs benefit from `page cache`, but the first reported 6,497 s epoch was a cold-to-warm run.
- **Fix stance:** No architecture change — consider `mmap` / `np.memmap` / pre-converted `.npy`, `nibabel` `dataobj` slicing, or a one-time conversion to `float32` + caching. Needs measurement; treat as **potential dominant** until a data-loading trace confirms.

#### [C-7] `BraTSAugmentor` is **pure `scipy.ndimage` on NumPy** — **Confirmed / Critical (most likely dominant)**

- **Location:** `src/data/augmentation.py:75-90` (pipeline order) and `94-176` (each transform)
  - `_rotation:94-108` — `scipy.ndimage.rotate` per channel (`for c in range(C)`), `order=1` + label `order=0`, 3 axis-pairs.
  - `_scaling:110-122` — `scipy.ndimage.zoom` per channel + crop/pad helpers.
  - `_gaussian_blur:131-135` — `gaussian_filter` per channel.
  - `_low_res_simulation:150-159` — **two** `zoom`s per channel (down then up).
- **Why it slows training:** These are high-quality but per-voxel CPU kernels. A single `rotate` on `4×128³` float32 at `order=1` costs tens of milliseconds *on one core*; the 8-stage sequence with per-channel Python loops can easily exceed the GPU's `~0.3-0.8 s` of actual compute per step, causing the DataLoader to be the long pole. The pipeline runs inside `DataLoader` workers, so `num_workers=4` (next item) determines whether the CPU can keep up. At `p_rotation=0.2` etc. expected ~1-2 heavy stages still fire per sample, so every few samples incur a rotation/zoom burst.
- **Expected impact:** If `num_workers` is too small for the per-sample CPU cost, the GPU will idle. This is the classic signature of a `DataLoader`-bound job: wall-clock dominated by CPU augmentation, not CUDA kernels.
- **Fix stance:** (All require measurement; none change the paper's stated augmentation *set*) — use GPU/batch augmentation (`MONAI`, `BatchGenerators`, `torchio`), `numba`/`torch.nn.functional` alternatives, lower probabilities for the most expensive stages first (`low_res`), or pre-augment/cache. Preserve the paper's augmentation list; change the implementation.

#### [C-8] DataLoader under-provisioned — **Confirmed / High**

- **Location:** `src/configs/wasmamba_config.py:115` + `src/engine/train.py:336-338`, `384-386`
  ```python
  num_workers = 4
  DataLoader(..., num_workers=cfg.num_workers, pin_memory=True)  # no persistent_workers, no prefetch_factor
  ```
  plus `src/engine/train.py:391-392`
  ```python
  image = batch['image'].to(device)   # non_blocking not set
  ```
- **Why it slows training:**
  1. `num_workers=4` may be far too few to hide the `scipy` augmentation cost; the comment at `wasmamba_config.py:106-115` even notes "2-4 is a reasonable default for a 4-core Kaggle" — but a local workstation often has 8-16+ cores; 4 will bottleneck.
  2. Missing `persistent_workers=True` — workers are torn down and respawned at every epoch boundary, re-importing `numpy/scipy/nibabel` and re-warming. Adds seconds per epoch transition + prevents worker-side caching.
  3. Missing `prefetch_factor` tuning — default 2 batches/worker may be too small when augmentation is bursty.
  4. `.to(device)` without `non_blocking=True` — with `pin_memory=True` the non-blocking path exists but is not used, so H2D copies serialize instead of overlapping with augmentation.
- **Expected impact:** Directly determines whether §C-7 hides or exposes GPU idle time.

#### [M-4] Random/center crop operates after full-volume load — **Confirmed / Low**

- **Location:** `src/data/brats_dataset.py:201-207`
- Load → `np.stack` → `random_crop`/`center_crop_or_pad`. You pay to decompress the full `240³` volume then discard ~60% of voxels. Functionally required given the current `nibabel` path, but a slice-aware loader or pre-cropped cache would reduce the preamble. Minor vs. augmentation cost.

### 3.5 Throughput and GPU-Utilization Analysis

#### [H-3] Gradient checkpointing overhead — **Confirmed / Medium (intentional)**

- **Location:** `src/configs/wasmamba_config.py:57` `use_checkpoint=True` + `src/models/wasmamba.py:584-585`, `:632-633`
  ```python
  if self.use_checkpoint: x = checkpoint.checkpoint(blk, x, use_reentrant=False)
  ```
- **Why it matters:** Activations are dropped after the forward and recomputed in the backward. The comment says "~30% slower, trades VRAM for speed on a 16GB T4". At `batch=1` and `128³` this may be the difference between OOM and running. It is **not a bug**; treat as a hardware-forced tax. Removing it on ≥24 GB VRAM is a legitimate speedup. Keep `use_reentrant=False` (correct for current PyTorch).

#### [H-4] `batch_size=1` + `BatchNorm{2d,3d}` — **Confirmed / High (correctness + throughput)**

- **Location:** `src/configs/wasmamba_config.py:125` (`batch_size=1`) + `src/models/wasmamba.py:231-253`, `:244-254` (`BatchNorm3d/2d`), and `src/engine/train.py:384` shuffle etc.
- **Why it matters (two effects):**
  1. **Throughput:** Batch 1 gives poor arithmetic intensity — kernel launch overhead (FFT, selective-scan, 4×Conv2d, CatConv) is amortized over 1 sample instead of 2+. Paper used `batch_size=2` on A6000 48 GB (`wasmamba_config.py:121-125` comment). Throughput roughly scales sub-linearly with batch, but even `1→2` is meaningful when each step is 6.5 s.
  2. **Statistical:** `BatchNorm` with batch 1 essentially becomes an `InstanceNorm` computed over `D*H*W` spatial positions — noisy statistics that hurt convergence and make `Edema Dice ~0.0001` style collapses more likely, which then waste epochs. This is a correctness concern as well.
- **Fix stance:** On ≥24 GB, go to `batch=2` and `use_checkpoint=False`; on 16 GB, prefer `accumulate_grad_batches` or switch `BatchNorm→GroupNorm` if batch must stay 1. Any norm change is a **training-behavior change** that should be ablated.

#### [H-5] No AMP, no `torch.compile` — **Potential (not a bug)**

- **Location:** `src/configs/wasmamba_config.py:119` `amp=False`; no scaler/autocast in `train.py`.
- FP32-only is correct for numerically sensitive FFT/selective-scan, and the project already forced FFT to FP32 (`wasmamba.py:476`). Adding `autocast(bfloat16)` outside the FFT block could be considered later, but it is explicitly a **behavior-changing** optimization and must not be assumed without a numerical check. Not included as a recommended fix by default.

#### [M-5] Validation HD95 cost is amortized — **Confirmed / Not a limiter**

- **Location:** `src/engine/train.py:464` + `src/engine/train.py:119-154` (`distance_transform_edt`, `binary_erosion` × 3 classes)
- With `val_interval=1` and 62 val cases, validation runs ~62 forwards + ~186 distance transforms once per 6,497 s. Even at 0.2-0.5 s per transform this is <2 min, not the hour-scale problem. Correctly restricted to validation only — do not micro-optimize this first.

### 3.6 Other Correctness-Adjacent Items (not perf limiters this epoch)

- `src/data/brats_dataset.py:51-53` `RAW_LABEL_TO_CLASS` mapping + `98-103` `_remap_labels` (auto-detect 0/1/2/4). Correct for BraTS; raw labels re-detected per load (not a perf issue).
- `src/engine/train.py:157-189` `make_splits` caching to `splits.json` — correct, prevents leakage.
- `src/data/augmentation.py:99-108` rotation axis_pairs `[(1,2),(1,3),(2,3)]` — rotates in the voxel index space correctly; validated.
- `src/utils/metrics.py` — intentionally unused in training (Synapse-only helpers). Not a perf item.
- `src/models/wasmamba.py:356` `torch.arange(dtype=torch.float32, device=device)` with `device=None` — creates on CPU then broadcast; trivial.

---

## 4. Training Pipeline Trace (where the 6.5 s goes)

```
Loop @ src/engine/train.py:372-482  (1,000 iterations / epoch)

  Per iteration:
   ┌─ DataLoader next() ──────────────────────────────────────────────┐
   │  worker (x4): nib.load → get_fdata (float64→float32) → zscore   │
   │             → random_crop 128³ → BraTSAugmentor (scipy rotate/    │
   │               zoom / gaussian_filter per channel) → stack →      │
   │             → pin_memory copy                                    │
   │  main:  batch['image'].to(device)  [blocking H2D, C-8]           │
   │  STALL if workers can't keep up → GPU idle (C-6/C-7/C-8)        │
   ├─ model(image) @ src/models/wasmamba.py:780-784                  │
   │  └─ VSSM → 8× WSSM( FFT(fftn→finconv→ifftn) + Conv3d +            │
   │           forward_corev0( Unfold/Fold rebuilt C-1 +              │
   │           4× Conv2d + selective_scan ) + catconv )               │
   │  + PatchMerging/PatchExpand + Final_PatchExpand                  │
   ├─ criterion(output,label) @ src/losses/losses.py:129-148         │
   │  └─ CE + nDiceLoss(one_hot C-5) — run once                      │
   ├─ loss.backward()  [checkpoint recomputes WSSM forwards H-3]      │
   ├─ optimizer.step()                                                │
   ├─ Logging duplication (C-2): CE + Dice run AGAIN + .item() sync   │
   └─ Train-Dice sync (C-3): softmax→argmax→.cpu().numpy()            │
      └─ .item()×3 (C-4) + pbar flush                                │

  Per epoch tail:
   ├─ scheduler.step() + torch.save(latest.pth)                      │
   └─ validate() 62× (forward + CE/Dice + HD95 via scipy)            │
```

A `DataLoader`-bound shape has a telltale sign: `nvidia-smi` shows **low GPU util / low SM occupancy** while CPU is saturated — the GPU is waiting for the next batch. Conversely, a model-bound shape would show GPU pinned at ~100% and DataLoader workers mostly idle. Only a traced run (`torch.profiler`, `Nsight`, or even `tqdm` + `DataLoader` timing) can decide which signature the 6,497 s exhibits; statically, both signatures are plausible, but the magnitudes strongly suggest **DataLoader is contributing at least as much as the model**.

---

## 5. Prioritized Recommendations

All are ordered by expected wall-clock leverage; each row states whether the fix changes the learned model.

| Prio | Fix | Files / Lines | Impact | Behavior change? | Effort |
|------|-----|---------------|--------|------------------|--------|
| **P0-1** | **Remove per-step sync and make logging async.** Compute train-Dice only every `print_interval` or not at all; move `.cpu()/.item()` out of the hot path. Keep the gradient intact. | `src/engine/train.py:413-420` (C-3), `:407-409` (C-4) | **Critical** — restores CUDA async overlap; should *reduce* GPU idle immediately. | No (logging only) | Tiny |
| **P0-2** | **Deduplicate loss / avoid second softmax.** Return `(loss, ce, dice)` from `PaperDiceCeLoss` or cache `softmax(output)`; call `_one_hot_encoder` once. | `src/losses/losses.py:77-90`, `129-148` + `src/engine/train.py:395-405` (C-2, C-5) | High — ~2× softmax/Dice/one-hot saved per step. | No | Small |
| **P0-3** | **Tune DataLoader to the workstation.** Raise `num_workers` to `cpu_count - 1` (measure), add `persistent_workers=True`, `prefetch_factor=4`, and `non_blocking=True` on H2D. | `src/configs/wasmamba_config.py:115`, `src/engine/train.py:336-338`, `384-386`, `391-392` (C-8) | High — determines whether C-7 stalls the GPU. | No | Tiny (config) |
| **P1-1** | **Cache or fuse the `Unfold`/`Fold` ops.** Create them once (or cache by `window`/`D`/`H`/`W`/`device`). Do not `to()` in forward. | `src/models/wasmamba.py:401-402` (C-1) | High for step time; also allocator/GC. | No | Small |
| **P1-2** | **Replace SciPy augmentation with a faster backend.** Options: `MONAI` / `torchio` / `BatchGenerators` / `torch.nn.functional.affine` + `kornia` on GPU, or at least lower `p_low_res`/`p_rotation` + single-call vectorized `zoom`. Pre-augment or cache to disk after first epoch. | `src/data/augmentation.py:75-176` (C-7) | **Most likely dominant** if DataLoader is the bottleneck (needs profiling to confirm magnitude). | Intended to be statistical-equivalent; treat as shape-preserving, ablate briefly. | Medium |
| **P1-3** | **Avoid per-sample `nib.load().get_fdata()` in the hot path.** One-time convert to float32 `.npy`/`.npz` or use `nibabel` proxy slicing / `mmap` so the epoch reads cached tensors. | `src/data/brats_dataset.py:184-195` (C-6) | High on cold cache; matters most on first epoch. | No | Medium (one-time conversion script) |
| **P2-1** | **Vectorize one-hot.** Replace `_one_hot_encoder` loop with `F.one_hot(target, num_classes).permute(0,4,1,2,3)` or equivalent. | `src/losses/losses.py:59-65` (C-5) | Medium per step, additive with deduplication. | No | Tiny |
| **P2-2** | **Alchemy for throughput on available VRAM:** `batch_size=2 + use_checkpoint=False` on ≥24 GB, otherwise `gradient_accumulation` (e.g., `accum=2` keeps stats saner) and/or `BatchNorm→GroupNorm` to fix batch-1 norm stats. | `src/configs/wasmamba_config.py:50,57,125`, `src/models/wasmamba.py:231,253` (H-3/H-4) | Medium throughput + real Dice improvement for `Edema` class. | **Yes** — norm/accum changes optimization trajectory; ablate and report. | Small-Medium |
| **P2-3** | **Fuse / stack the 4× y-convs** (`y1conv…y4conv`) with `torch.stack` / grouped conv. | `src/models/wasmamba.py:500-514` (H-1) | Medium, kernel-launch bound. | No (if weights preserved) | Small |
| **P3** | **Minor:** `optimizer.zero_grad(set_to_none=True)`, reduce `.contiguous()` copies, pre-allocate one-hot buffer. | `src/engine/train.py:394`, `src/models/wasmamba.py:473,...` | Low but free. | No | Tiny |
| **Defer** | **Mixed precision / `torch.compile`** | `src/configs/wasmamba_config.py:119` | Potential but explicitly changes numerics; only after FPS target and correctness gate are met. | **Yes** | Medium + validation |

> No recommendation above changes the **training objective** (Dice+CE), the optimizer (`Adam betas=(0.7,0.999) lr=0.01 wd=3e-5`), the patch/dataset split (`128³`, `80:5:15`), or the WAS-Mamba architecture itself. P1-2 is an implementation swap for the same augmentation list; P2-2 is the only deliberately behavior-changing item, flagged as such.

---

## 6. Confirmed vs. Potential Issues

**Confirmed (static inspection, no profiler needed):**
C-1, C-2, C-3, C-4, C-5, C-6, C-7 (code shape), C-8 (missing `persistent_workers`/`non_blocking`), H-1, H-3, H-4, M-1..M-3, and the loss/augmentation duplication.

**Potential / magnitude needs a profiled run:**
- Whether the data path is *the* bottleneck vs. the model (both are heavy; only a trace distinguishes). Mark C-6/C-7/C-8 magnitude as "potential dominant" pending `torch.profiler` / `nvidia-smi dmon` / per-step timing of `DataLoader` vs. `model+backward`.
- Exact cost of FFT vs. selective-scan vs. four `Conv2d`s within `WSSM` — all are non-trivial but their ordering requires a CUDA trace.
- Disk-cache effect (cold first epoch vs. warm next epochs).
- Impact of gradient checkpointing on this specific VRAM ceiling (H-3).

**Cannot be verified without a run:** Real GPU util %, SM occupancy, CPU `iowait` vs. user time, allocator fragmentation, and per-op CUDA time. Any future optimization PR should include a before/after `torch.profiler` or `Nsight` table — not synthesized percentages.

---

## 7. Analysis of the Training Pipeline and GPU Utilization

**Wall-clock accounting:** `6,497 s / 1,000 steps ≈ 6.5 s` per `forward + loss + backward + optimizer + logging`. At `128³` and depth-1, a well-fed A100/V100 would typically execute the same `forward+backward` (including 8× FFT + selective-scan with checkpointing) in a fraction of this; 6.5 s suggests overlap is broken.

**Two idle signatures, same symptom:**

1. **DataLoader-bound:** Workers saturated on `scipy` rotation/zoom/gaussian (`augmentation.py:94-159`) + `nib.load` (`brats_dataset.py:188`). The GPU finishes the prior batch, then waits for `DataLoader.next()` — `nvidia-smi util` low, CPU high. Falls as `num_workers` increases up to core count.
2. **Sync-bound:** Even if the loader keeps up, per-step `.cpu()/.item()/.numpy()` (`train.py:407,413`) stalls the default CUDA stream (host waits on device). The GPU can't build depth in its kernel queue, artificially serializing what should be overlapped.

The observed log is consistent with **both** being active — duplicated loss (C-2) and per-step Dice sync (C-3) force stalls regardless of how fast the DataLoader is, while the DataLoader itself would still need tuning to keep up once stalls are removed. This is why P0-1/P0-2/P0-3 should be addressed as a group, then a single `torch.profiler` run will reveal the next limiter (FFT vs. selective-scan vs. remaining augmentation).

**Secondary effects:**

- Checkpointing (H-3) *increases* CUDA work per step (recompute) while *decreasing* VRAM. If VRAM headroom exists (≥24 GB), it is pure overhead — on 16 GB it is necessary.
- `batch_size=1` (H-4) lowers arithmetic intensity: launch overhead (FFT, scan, 4× Conv2d) is divided by 1 sample, not amortized. It also makes `BatchNorm` stats noisy, which often manifests as one class's Dice collapsed to `~0` for many steps (your `Edema 0.0001` is a typical symptom).
- Validation (once/epoch, amortized `~106 s` if 62 cases, per `train.py:464`) is not material.

---

## 8. Step-by-Step Action Plan

> Do not batch all changes — apply P0 as a group (they are safe and non-behavior-changing), measure, then pick one P1.

**Phase 0 — Instrument (before any code change)**

1. Add a tiny timing harness to `train.py:390-434` — record `t_data = time after DataLoader.next()`, `t_forward`, `t_loss`, `t_backward`, `t_optim`, `t_logging` per step for 10 warm steps. Also run a single untimed pass of `torch.profiler` (even CPU-only) to capture operator names.
   - Collect `nvidia-smi dmon`, `htop` (CPU), and `iostat` if available.

**Phase 1 — Hot-path sync + dedup + DataLoader (non-behavior-changing)**

2. Patch `train.py:395-427` per P0-1/P0-2: compute CE/Dice components once in `PaperDiceCeLoss` (return tuple), and compute train Dice only when `step % print_interval == 0` or via a flag (`--log_train_dice`). Remove `.item()` from the hot path; keep a tensor-format epoch accumulator.
3. In `losses.py:59-65`, replace `_one_hot_encoder` with `F.one_hot`.
4. In `train.py:336,384`, set `persistent_workers=True` (when `num_workers>0`), `prefetch_factor=4`, `pin_memory=True` stays, and `batch['image'].to(device, non_blocking=True)` / same for `label`.

**Phase 2 — Validate Phase 1**

5. Re-run 50-100 steps (not a full epoch) with the same harness. Confirm:
   - `t_logging` drops and `GPU util` rises (stall fix).
   - `t_data` falls as `num_workers` scales.
   - Wall-clock per 50 steps improves. Record the new bottleneck (is it still `t_data`/CPU or now `forward+backward`/CUDA?).

**Phase 3 — Address whichever phase-2 profile dominates**

6. **If `t_data` still dominates:** tackle `augmentation.py:75-176` (P1-2). First, reduce `p_low_res_simulation` (the two-`zoom` op) and measure. If not sufficient, swap augmentation backend to a batched/GPU path (MONAI/torchio) — keep the *same* augmentation set, only the implementation changes. In parallel, convert the BraTS cache to `.npy` float32 per `brats_dataset.py:184` (P1-3) so `nib.load` cost disappears on warm runs.
7. **If CUDA/forward dominates:** fuse `Unfold/Fold` cache (`wasmamba.py:401-402`, P1-1) and stack the 4× `y1conv…y4conv` (`:500-514`, P2-3). Re-profile with `torch.profiler` to confirm which of `fftn`/`ifftn` vs. `selective_scan` vs. those `Conv2d`s is the remaining kernel.

**Phase 4 — Throughput / correctness (behavior-changing, report explicitly)**

8. Revisit `batch_size` / norm layer choice per H-3/H-4. Try, in order: `batch=2, use_checkpoint=False` if VRAM allows → gradient accumulation (`accum=2,4`) if not → `BatchNorm→GroupNorm` for batch-1 stability. Each variant gets its own run and validation Dice curve; the report should state which config produced each result.

**Phase 5 — Optional later**

9. Mixed precision / `torch.compile` / `channels_last_3d` only after the above converges and only if a second performance target remains. Requires numerical verification for FFT/selective-scan.

---

## 9. Conclusion — Most Likely Reason for the 6,497 s Epoch

The 6,497 s is **not explained by model depth** (`[1,1,1,1]` is the cheapest WAS-Mamba). The most likely combined explanation is:

**Primary:** The **augmentation + nibabel loading path** (`src/data/augmentation.py` SciPy per-volume work + `src/data/brats_dataset.py:188` per-sample inflate) under a `DataLoader` configured with only 4 workers and **without** `persistent_workers`/`prefetch_factor`/`non_blocking` (`src/configs/wasmamba_config.py:115`, `src/engine/train.py:336,384,391`). This starves the GPU.

**Co-limiter:** **Forced synchronization every step** (`train.py:413` `softmax→argmax→.cpu().numpy()` and `train.py:407` `.item()`×3) breaks CUDA async, so even if the DataLoader were tuned, the GPU still cannot queue depth. Combined with **duplicated loss compute** (`train.py:395-405`, `losses.py:59-90`) this adds non-trivial CPU + GPU work per step that is entirely removable.

**Meaningful but secondary:** Intentional `use_checkpoint=True` recompute (`~30%`, `wasmamba.py:584`) and `batch_size=1` launch overhead (`wasmamba_config.py:125`). These are real but would not alone produce 6.5 s/step on a modern GPU.

> Net: fix P0 (sync + dedup + DataLoader) first — that unmasks the true limiter — then a single `torch.profiler` pass will prove whether the next target must be the augmentation backend (P1-2) or the model-forward heavy ops (P1-1/P2-3). Any remaining proposal that changes Dice (batch/norm/AMP) should be treated as an explicit experiment, not an invisible optimization.

---

## 10. Appendix — Consolidated Index

| ID | File | Lines | Title | Confirmed? |
|----|------|-------|-------|------------|
| C-1 | `src/models/wasmamba.py` | 401-402 | Rebuilds `Unfold`/`Fold` per forward | Yes |
| C-2 | `src/engine/train.py` | 395-405 | Loss computed twice | Yes |
| C-3 | `src/engine/train.py` | 413-420 | Per-step `.cpu().numpy()` sync | Yes |
| C-4 | `src/engine/train.py` | 407-409 | `.item()`×3 per step sync | Yes |
| C-5 | `src/losses/losses.py` | 59-90, 129-148 | One-hot via Python loop + repeated | Yes |
| C-6 | `src/data/brats_dataset.py` | 184-195 | Full-volume `get_fdata()` per sample | Yes |
| C-7 | `src/data/augmentation.py` | 75-176 | SciPy CPU augmentation per volume | Yes (magnitude needs profile) |
| C-8 | `src/configs/wasmamba_config.py` / `src/engine/train.py` | 115 / 336,384,391 | Under-provisioned DataLoader | Yes |
| H-1 | `src/models/wasmamba.py` | 500-514 | 4× `Conv2d` via `B*D` reshape | Yes |
| H-2 | `src/models/wasmamba.py` | 475-493 | FFT per block by design | Yes (architectural) |
| H-3 | `src/configs/wasmamba_config.py` / `src/models/wasmamba.py` | 57 / 584,632 | Gradient checkpointing tax | Yes |
| H-4 | `src/configs/wasmamba_config.py` / `src/models/wasmamba.py` | 125 / 231,244,253 | `batch=1` + `BatchNorm` | Yes |
| H-5 | `src/configs/wasmamba_config.py` | 119 | No AMP (intentional) | — |
| M-1 | `src/models/wasmamba.py` | 473,417-447 | `permute`/`contiguous` churn | Yes |
| M-2 | `src/engine/train.py` | 394 | `zero_grad(set_to_none)` | Yes |
| M-3 | `src/engine/train.py` | 435,445 | Scheduler/checkpoint ok | — |
| M-5 | `src/engine/train.py` | 119-154,464 | HD95 amortized | Yes |

*No invented speedups. Items marked "magnitude needs profile" require a traced run to apportion seconds; everything else is structurally certain.*
