# CODE EXPLAINED — WAS-Mamba BraTS Pipeline (Detailed)

> **Branch:** `perf/verified-lowrisk` | Every explanation below traces to the actual code — line numbers included.

---

## 1. How Many Slices? 2D vs 3D

| Concept | Value in Code |
| :--- | :--- |
| **Raw BraTS case on disk** | NIfTI `240 × 240 × 155` voxels — ~155 axial slices, 4 modalities (`_flair`, `_t1`, `_t1ce`, `_t2`) + `_seg`. Loaded at `brats_dataset.py:188` via `nibabel.load().get_fdata()`. |
| **What the network actually sees** | **3D volume `4 × 128 × 128 × 128` = 2,097,152 voxels**. Not 2D slices. See `wasmamba_config.py:64-67` (`input_size_h/w/c = 128`) and `brats_dataset.py:197-207`. |
| **How we get there** | `240×240×155` → `_random_crop` (train, `brats_dataset.py:142`) or `_center_crop_or_pad` (val, `:106`) → fixed `128³`. If volume <128 on any axis, zero-padded; if >128, center-cropped. |
| **Tokens after PatchEmbed** | `PatchEmbed` (`wasmamba.py:92`) uses `Conv3d kernel=2 stride=2` → `128/2 = 64` per axis → `64×64×64 = 262,144 tokens`, channel `96`. So one token = one `2×2×2` patch. |
| **Only place we treat D as 2D** | Inside WSSM `y1conv..y4conv` (`wasmamba.py:511-525`): `y1_in.reshape(B*D, C, H, W)` → `Conv2d` per axial slice, then reshape back. This is an efficiency trick (treat depth as batch), not a 2D model. |

**Answer:** We never train on 2D slices. Every input is a full 3D volume of **128 slices per axis**. Raw data has ~155 slices; we crop to 128.

---

## 2. `src/data/brats_dataset.py` — Loading & Preprocessing

### `MODALITY_SUFFIXES` & `SEG_SUFFIX` (`:46`)
- List `['_flair','_t1','_t1ce','_t2']` and `'_seg'` — without `.nii.gz` extension, because `_find_volume` searches both `.nii.gz` and `.nii` recursively (`:64-80`). Handles the Kaggle BraTS2021 nesting (some files inside `*_flair.nii/` folder).

### `list_case_ids` (`:55`) + `CASE_ID_RE` (`:48`)
- Technique: **Regex `^BraTS\d{4}_\d+$`** filters real case folders from stray files. Fallback `or candidates` if none match (backward compatible).
- Used by `train.py:make_splits` to get reproducible 80:5:15 splits.

### `_find_volume` (`:64`)
- **Technique:** Recursive `glob **/*suffix*.ext` for both `.nii.gz` and `.nii`, sorted, exact-match priority (`{case_id}{suffix}.nii.gz`). This fixes the crucial bug where flat `glob(case_dir/*suffix)` missed nested volumes.

### `_zscore_normalize` (`:83`)
- **Technique:** **Per-modality brain-masked z-score**, standard in nnU-Net/nnFormer. Mask = `volume > 0` (background is 0). `mean/std` computed only on brain voxels, then `(volume-mean)/std`, background forced to 0. Prevents background from skewing normalization. Paper doesn't specify this — flagged as convention.

### `_remap_labels` (`:97`)
- **Technique:** **Label remapping `0,1,2,4 → 0,1,2,3`**. BraTS raw uses `4` for Enhancing Tumor (label `3` unused). `CrossEntropyLoss` and `F.one_hot` require contiguous `0..3`. If `4` absent, already remapped → passthrough.

### `_center_crop_or_pad` (`:106`) & `_random_crop` (`:142`)
- **Center crop/pad:** Handles both `(C,H,W,D)` and `(H,W,D)`. Pads symmetrically if smaller, else center-crops. Used for val.
- **Random crop:** Uniform `randint` per axis. Same `(h0,w0,d0)` applied to image and label — joint spatial augmentation.

### `BratsDataset` class (`:154`)
- `__init__` (`:171`): Takes `case_ids` explicitly (caller controls split), `crop_size=(128,128,128)`, creates `BraTSAugmentor` only if `split=='train'` and `augment=True`.
- `_load_case` (`:184`): Loops 4 modalities → `nib.load` → `astype float32` → `_zscore_normalize` → `np.stack` → `(4,H,W,D)`. Label loaded separately → `_remap_labels`.
- `__getitem__` (`:197`): Train → `_random_crop` → `augmentor(image,label)` if present. Val → `_center_crop_or_pad` both. Returns `{'image': (4,128,128,128) float32, 'label': (128,128,128) int64, 'case_id': str}` as torch tensors.

---

## 3. `src/data/augmentation.py` — 8-Stage Augmentation (Train Only)

**Source:** Paper says "followed nnFormer/UNETR++" which lists `rotation, scaling, gaussian noise, gaussian blur, brightness/contrast, low-res simulation, gamma, mirroring` in that order (`:8`). Probabilities below are **nnU-Net public defaults**, not verified against nnFormer code — flagged in docstring.

**Applied in `BratsDataset.__getitem__` only if `split=='train'`. Val never augmented.**

| # | Method | `p` | Code (`:94-176`) | Technique Details |
|---|--------|-----|-------------------|-------------------|
| 1 | **Rotation** | 0.2 | `_rotation:94` | Pick random axis pair from `[(1,2),(1,3),(2,3)]`, angle `U(-15°,15°)`. `scipy.ndimage.rotate` per channel: image `order=1` (linear), label `order=0` (nearest, preserves labels), `reshape=False`, `mode='nearest'`. |
| 2 | **Scaling** | 0.2 | `_scaling:110` | Factor `U(0.85,1.25)`. `scipy.ndimage.zoom` per channel (`order=1` image, `order=0` label) then `_center_crop_or_pad_chw/hwd` back to original `128³`. |
| 3 | **Gaussian Noise** | 0.15 | `_gaussian_noise:124` | `std U(0,0.1)`, `noise ~ N(0,std)` same shape as `image`, added directly. |
| 4 | **Gaussian Blur** | 0.2 | `_gaussian_blur:131` | `sigma U(0.5,1.5)`, `scipy.ndimage.gaussian_filter` per channel (3D isotropic blur). |
| 5 | **Brightness** | 0.15 | `_brightness:137` | `factor U(0.7,1.3)`, `image * factor` (global multiply). |
| 6 | **Contrast** | 0.15 | `_contrast:143` | `factor U(0.65,1.5)`, per-channel mean `image.mean(axis 1,2,3, keepdims)`, `(image-mean)*factor+mean`. |
| 7 | **Low-Res Simulation** | 0.125 | `_low_res_simulation:150` | Factor `U(0.5,1.0)`, down `zoom(factor)` per channel then up `zoom(orig/down)` per channel → simulates thick-slice acquisition. Then crop/pad back. |
| 8 | **Gamma** | 0.15 | `_gamma:161` | Per-channel min/max normalize to `[0,1]`, `power(gamma) U(0.7,1.5)`, rescale back. Enhances non-linear intensity. |
| 9 | **Mirroring** | 0.5 per axis | `_mirror:171` | Independently for axes `1,2,3` (H,W,D), `np.flip` image on that axis, label on `axis-1`. `ascontiguousarray` to keep memory contiguous. |

**Helpers:** `_center_crop_or_pad_chw/hwd` (`:179`) — same logic as dataset's crop but for `(C,H,W,D)` and `(H,W,D)` separately, used to restore shape after zoom.

---

## 4. `src/configs/wasmamba_config.py` — All Hyperparameters

| Group | Key | Value | Origin |
|-------|-----|-------|--------|
| **Data** | `input_size 128³`, `patch 2³` | `:64-67` | Paper IV-B: BraTS trained at `128×128×128`, patch `2×2×2` |
| | `train/val/test 80:5:15` | `:80-82` | Paper IV-A.4 |
| | `num_classes 4`, `input_channels 4` | `:42,49` | Paper: 3 tumor types + background |
| **Model** | `depths [1,1,1,1]`, `depths_decoder [1,1,1,1]` | `:50-51` | This project: smallest WAS-Mamba (8 blocks). Paper doesn't specify depths for BraTS. |
| | `dims [96,192,384,768]` | `wasmamba.py:651` | VSSM default |
| | `use_checkpoint True` | `:57` | Fits 16GB (recomputes activations, ~30% slower). Paper A6000 48GB didn't need it. |
| | `drop_path 0.2` | `:52` | Regularization |
| **Training** | `batch 1` | `:124` | Hardware: `batch 2` would OOM even with checkpointing. Paper used 2 on A6000. |
| | `num_workers 8` | `:114` | Optimized: persistent workers + prefetch. Was 4. |
| | `Adam lr 0.01, β1 0.7, β2 0.999, wd 3e-5` | `:139-143` | Paper IV-B (note β1 0.7 ≠ PyTorch default 0.9) |
| | `PolyLR power 0.9` | `:148-150` | nnFormer via UNETR++: `lr*(1-epoch/epochs)^0.9` |
| | `epochs 1000` | `:128` | Paper |
| | `criterion PaperDiceCeLoss` | `:100` | Paper Eq.13: Dice + CE |

**Deferred to nnFormer:** All augmentation params, as above.

---

## 5. `src/models/wasmamba.py` — Architecture Step-by-Step

### 5.1 `PatchEmbed` (`:92`) — Tokens
- `Conv3d(in_chans=4, embed_dim=96, kernel=2, stride=2)` → `(B,96,64,64,64)` → `permute → (B,64,64,64,96)` → `LayerNorm(96)` → `Dropout`.
- **Technique:** Non-overlapping `2³` convolution, exactly like ViT but 3D.

### 5.2 `PatchMerging` (`:109`) — Downsample ×2
- **Technique:** Takes 8 sub-cubes at strides `0::2` and `1::2` on D,H,W (`:125-132`: `x0..x7`), concats on channel → `(B, D/2, H/2, W/2, 8*C)`, then `LayerNorm(8*C)` → `Linear(8*C → 2*C)` (`:113`). Padding logic handles odd D/H/W (`:118-142`). Result: spatial halved, channel doubled.

### 5.3 `PatchExpand` & `Final_PatchExpand` (`:150,180`) — Upsample ×2
- **Technique:** `Linear(C*2 → 4*C)` then `einops.rearrange('b d h w (p1 p2 p3 c) → b (d p1)(h p2)(w p3) c', p1=p2=p3=2)` interleaves channels into spatial. `Linear` expands `C→4C`, rearrange consumes `8` spatial slots leaving `C/2`. Then `LayerNorm(C/2)`. Inverse of Merging. Fixed bug: was `dim_scale**3` (8×) incorrectly, now `dim_scale**2` (4×).

### 5.4 `WSSM` (`:202`) — The Core Block (Heart of Paper)

**Overview:** Each WSSM replaces Transformer Attention. Input `(B,D,H,W,C)` → output same shape.

**Step A — Input Projection (`:480-484`):**
- `in_proj: Linear(C → 2*d_inner)` where `d_inner=expand*C` (`expand=2`, e.g. `C=96 → d_inner=192`). Split into `x` (content) and `z` (gate), each `d_inner`. `x` permuted to `(B,d_inner,D,H,W)` for 3D convs.

**Step B — FFT Branch (`:486-506`):**
- **Purpose:** Global frequency context to compensate for windowing's local-only view (WSSM in paper Fig.1c).
- `fftn(x, dim=2,3,4)` → complex `re+i·im` in **FP32** (`x.float()`, `with torch.amp.autocast(enabled=False)` to avoid `ComplexHalf`).
- `finconv` (depthwise `Conv3d 3³`, `groups=d_inner`) applied **separately** to `re` and `im` with bias only on `re` (`freq_imag - bias.view(1,-1,1,1,1)` in `:494-497` — mathematically `W·re+b + i·W·im`).
- `torch.complex(re', im') → ifftn → .real → to(dtype)` back to spatial.
- `concat([x, freq], dim=1)` → `384 ch` → `fftconv` (`Conv3d 2*d_inner→d_inner + BN + SiLU`) → `out1` (`B,d_inner,D,H,W`). (Cached `fftn/ifftn` are heavy — 16 per forward for 8 blocks.)

**Step C — Mamba Branch (`:508-509`):**
- `x → SiLU(Conv3d(depthwise 3³, groups=d_inner))` → `forward_core` → `y1,y2,y3,y4` each `B,d_inner,D,H,W`.

**Step D — `forward_corev0` (`:380`) — Windowed Selective Scan:**
- **Window:** `window=int(W/8)` (`n=8`, e.g. W=64→window=8), `L=D·H·W`, `num_windows=L//window`.
- **Cache:** `Unfold(kernel=(1,window), stride=(1,window))` and `Fold(output=(1,L), ...)` cached by `(window,L,device)` (`:406-414`) — was rebuilt every forward, now once per resolution.
- **4 Views** (`:426-440`):
  1. `xtf` (original) → `flatten(2).unsqueeze(2)` → `Unfold`
  2. `shifted` — `torch.roll(x, shift=W/16, dims 2,3,4)` → Unfold
  3. `transposed` — `transpose(3,4).flip(3,4)` (H↔W swap) → Unfold
  4. `shifted transposed` — roll of transposed → Unfold
  - Fallback if `W%8≠0`: direct transposes without Unfold.
- **Stack** `xs = stack(4 views)` → `B,4,C,L` → reshape `B,4,C,L`.
- **Mamba params** (`:442-453`): `x_proj_weight (4, C, dt_rank+d_state*2)`, `dt_proj_weight (4, d_inner, dt_rank)`, `A_logs` (`4*d_inner, d_state`), `Ds` (`4*d_inner`). `x_dbl = einsum(xs, x_proj)`, split into `dts,Bs,Cs`, `dts = einsum(dts, dt_proj)`.
- **Selective scan** (`:455`): `selective_scan_fn(xs_float, dts, As=-exp(A_logs), Bs, Cs, Ds, delta_bias=dt_proj_bias)` — CUDA kernel, 4 groups parallel, linear-complexity SSM (replaces attention).
- **Unpatch** (`:465-476`): `view(B,4,-1,num_windows)` → `Fold` → `view(B,-1,D,H,W)` per group → invert roll/flip/transpose → `y1,y2,y3,y4`.

**Step E — Fusion (`:511-536`):**
- For each `y_i`: `y_i_in = concat([out1, y_i], dim=1)` → `384 ch` → `reshape(B*D, C, H, W)` → `y_i_conv` (`Conv2d 2*d_inner→d_inner, groups=d_inner + BN + SiLU`) → `reshape(B,-1,D,H,W)`. Per-D-slice 2D conv — depth treated as batch.
- `out2 = y1'+y2'+y3'+y4'` → `catconv` (depthwise `Conv3d 3³ + BN + SiLU`).
- **Gating:** `z → resproj Linear → permute → (B,d_inner,D,H,W)`, then `y = catconv(out2) * SiLU(z)` → `permute → (B,D,H,W,d_inner)`.
- `out_proj: Linear(d_inner→C)` → `Dropout` → `(B,D,H,W,C)` output.

### 5.5 `WASBlock` (`:539`) & `WASLayer` (`:547`) / `WASLayer_up` (`:593`)
- **WASBlock:** `x + DropPath(WSSM(LayerNorm(x)))` — residual + stochastic depth, identical to Transformer block (`:553`).
- **WASLayer:** `depth` copies of `WASBlock` + optional `downsample=PatchMerging`. With `use_checkpoint=True`, `torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)` (`:595`) trades compute for VRAM.
- **WASLayer_up:** `upsample=PatchExpand` (first) then `WASBlock`s. Mirrors encoder.

### 5.6 `VSSM` (`:639`) & `WASMamba` (`:751`) — U-Net Assembly
- **VSSM:** `patch_embed → pos_drop → 4× WASLayer (with merges, save `skip_list`) → 4× WASLayer_up (with expands, `x + skip_list[-inx]` for `inx>0` `:744`) → `final_up → permute → Conv3d→BN→SiLU ×2 → Conv3d → 4 classes` (`:736-753`). `dims [96,192,384,768]`.
- **WASMamba:** Wrapper. Handles `input 1 channel → repeat to 3` legacy (`:793`). Single forward `wamba(x)`.

---

## 6. `src/losses/losses.py` — Loss Functions

| Class | Technique | When Used |
|-------|-----------|-----------|
| `BCELoss` | `BCE` on `view(B,-1)` flattened. | Legacy, not used for BraTS. |
| `DiceLoss` | `smooth=1`, `1 - 2·intersection/(sum pred + sum gt)`. Single-class. | Legacy. |
| **`nDiceLoss` (`:51`)** | **Multi-class Dice** — `F.one_hot(target,4).permute(0,4,1,2,3)` (`:64` vectorized, was Python loop), `softmax(inputs,dim=1)` if `softmax=True`, per-class `2·sum(score·target)/(sum score²+sum target²+1e-5)`, then mean over `4` classes. Optimized. | Core of BraTS loss. |
| `CeDiceLoss` | `CE` commented out — actually just Dice. | Synapse config legacy, **do not use** for BraTS. |
| `BceDiceLoss` | `wb*BCE + wd*Dice`. | Legacy. |
| **`PaperDiceCeLoss` (`:128`)** | **Paper Eq.13:** `L = CrossEntropy + nDiceLoss(softmax=True)`. `celoss=CrossEntropyLoss`, `diceloss=nDiceLoss(4)`. `forward_with_components` (`:149`) returns `(total, ce, dice)` in one pass — avoids double `softmax`/`log_softmax`. **Used:** `wasmamba_config.py:100 criterion = PaperDiceCeLoss(4)`. | BraTS training loss. |
| `GT_BceDiceLoss` | Deep supervision `0.1/0.2/0.3/0.4/0.5` weighted BceDice on 5 outputs. | Not applicable — WASMamba returns single tensor. |

**Paper Eq.13:** `L = 1 - Σ(2·ΣTv,i·Fv,i / (ΣT²+ΣF²) + ΣTv,i log Fv,i)` — i=classes, v=voxels. `2·intersect/(sum²)` is Dice, `log` is CE.

---

## 7. `src/engine/train.py` — Training Pipeline

### `make_splits` (`:152`)
- **Technique:** 80:5:15 `int(n*ratio)`, `random.Random(seed=42).shuffle`, cached to `splits.json`. Reused on resume — prevents leakage.

### `_epoch_train_subset` (`:187`)
- **Technique:** Rotating window for `--max_train_cases`. If `None` or ≥ `n`, return full list. Else `start=((epoch-1)*k)%n`, `end=start+k`, wrap-around slice. E.g. `1000 cases, k=250`: epoch1 `0-249`, epoch2 `250-499`… over 4 epochs full set covered once.

### `validate` (`:210`)
- One forward per val batch (`batch_size=1`), `forward_with_components` for single-pass `CE+Dice`, then **per-class** `Dice (_dice_score :95)` and `HD95 (_hd95_score :114)` over 3 foreground classes. HD95: `border = mask ^ binary_erosion`, `distance_transform_edt(~border)` both directions, `percentile 95`. Uses `nanmean` (`:253`) — absent GT class = `nan`, not 0. Not run per training step.

### `main` — DataLoader (`:327-393`)
- **Val loader:** `BratsDataset(..., split='val')`, `DataLoader(num_workers=8, pin_memory, persistent_workers=True, prefetch_factor=2)` if `workers>0` (`:329`), else no persistent flag (Windows spawn safe).
- **Train dataset:** `BratsDataset(..., case_ids=splits['train'], crop_size 128³)` — holds **full** list fixed.
- **Train sampler:** `case_to_idx = {cid: idx in splits['train']}`, `SubsetRandomSampler(indices)` where `indices = [case_to_idx[cid] for cid in _epoch_train_subset(..., start_epoch)]`. This fixes `persistent_workers` staleness — workers hold fixed dataset, sampler tells which indices to draw; `indices` refreshed each epoch at `:399-400` to the new rotating window (verified: full set when `max_train_cases=None`, rotating when set, resume from `start_epoch`).
- **Train loader:** `DataLoader(train_dataset, sampler=train_sampler, batch_size=1, num_workers=8, pin_memory, persistent_workers=True, prefetch=2)` — **created once outside epoch loop** (`:373`), reused. `shuffle` not used with `sampler` (mutually exclusive).

### `main` — Epoch Loop (`:390-506`)
- `for epoch in range(start_epoch, 1000+1)`: sets `model.train()`, **refreshes `train_sampler.indices`** for rotating window (`:399`), then `tqdm(enumerate(train_loader))`.
- Per step (`:410-453`):
  - `image/label.to(device, non_blocking=True)` — overlaps H2D with compute.
  - `optimizer.zero_grad(set_to_none=True)` — frees grad buffers, not memsets.
  - `output = model(image)` → `loss,ce,dice = criterion.forward_with_components(output,label)` — **single pass** (was two).
  - `loss.backward()` → `optimizer.step()` (Adam β1 0.7).
  - **Accumulators** `epoch_loss_t/ce_t/dice_t` as device tensors (`torch.tensor(0, device)`) — no per-step `.item()` sync.
  - **Throttled logging:** `do_log = (step%20==0) or last batch` (`:428`). Only then: single `loss.item()/ce.item()/dice.item()`, `argmax(softmax(output)) → cpu().numpy()` → `_dice_score` per class → `pbar.set_postfix` + `logger.info`. Previously every step did this sync.
- After loop: `scheduler.step()` (PolyLR), `mean = (epoch_t / n_steps).item()` (single sync per metric), `_format_per_class` for 3 classes, `torch.save(latest.pth)` every epoch, val then `best.pth` on Dice ↑, summary print+log.

### Other Helpers
- `_worker_init_fn` (`:71`): Reseeds `numpy`/`random` from `torch.initial_seed()` per worker — fixes `np.random.*` not being auto-reseeded by PyTorch.
- `_format_per_class`, `_dice_score`, `_hd95_score`: Pure numpy/scipy, val-only heavy path.

---

## 8. `src/utils/train_utils.py` — Optimizer & Scheduler

| Function | Technique |
|----------|-----------|
| `set_seed` (`:24`) | `PYTHONHASHSEED + random + np.random + torch.manual + cuda + cudnn.benchmark False + deterministic True` — reproducible. |
| `get_logger` (`:39`) | `TimedRotatingFileHandler` daily, `train.info.log`. |
| `get_optimizer` (`:80`) | Dispatch on `config.opt` (Adam here): `torch.optim.Adam(lr=0.01, betas=(0.7,0.999), eps=1e-8, wd=3e-5, amsgrad False)`. |
| `get_scheduler` (`:169`) | Dispatch on `config.sch` (PolyLR here): `LambdaLR((1-epoch/epochs)^0.9)` (`:232`). Others (StepLR etc) unused. |

---

## 9. End-to-End Data Flow (One Training Step)

```
BraTS NIfTI 240³ ×5 (4 mod + seg)
  → BratsDataset._load_case: nib.load → z-score (brain mask) → stack 4×HWD
  → random crop 128³ (joint image+label)
  → BraTSAugmentor: 8 augments in nnFormer order (scipy, probs p=0.12-0.5)
  → torch tensors 4×128³ + label 128³
  → DataLoader×8 → pin_memory → non_blocking to CUDA

→ WASMamba: PatchEmbed → 64³,96 → WASLayer1 (WSSM: FFT global + 4-window Mamba + fuse+gate) → Merge → 32³,192 → ... → bottleneck 8³,768
          → decoder 4× (Expand ↑2 + skip add + WASLayer) → final_up → 128³,48 → Conv3d×3 → logits 4×128³

→ PaperDiceCeLoss: CE(logits,label) + Dice(softmax(logits), one_hot(label))
→ loss.backward() [checkpoint recomputes WSSM forwards]
→ Adam step → PolyLR decay → log every 20 steps → validate once/epoch → save latest.pth + best.pth
```

---

*All files: `src/data/brats_dataset.py`, `src/data/augmentation.py`, `src/data/prepare_brats.py`, `src/configs/wasmamba_config.py`, `src/models/wasmamba.py`, `src/losses/losses.py`, `src/engine/train.py`, `src/utils/train_utils.py` — branch `perf/verified-lowrisk`.*
