# TRAINING_OPTIMIZATION_CHANGELOG — WAS-Mamba Verified Low-Risk

**Branch:** `perf/verified-lowrisk` (branched from `main` at `f1dbef8`)
**Date:** 2026-05-11
**Scope:** Only verified, low-risk fixes from `TRAINING_PERFORMANCE_AUDIT.md`. No training was started, no GPU benchmark was run.

---

## 1. Protection of Existing Work

- Created branch `perf/verified-lowrisk` before any edit (`git checkout -b perf/verified-lowrisk` from `main`).
- All checkpoint I/O paths unchanged (`results/checkpoints/latest.pth`, `best.pth`, `splits.json`). No checkpoint was deleted or overwritten. Resume logic (`src/engine/train.py:358-367`) is compatible: `state_dict` keys are unchanged, no new parameters, no optimizer/scheduler config change.
- Original workload preserved: architecture, depths, loss objective, optimizer, scheduler, dataset split, augmentation list, precision all untouched (see §4).

---

## 2. Files Modified

| File | Change summary |
|------|---------------|
| `src/losses/losses.py` | C-5: vectorized one-hot; removed per-class `.item()` sync; added `forward_with_components` |
| `src/models/wasmamba.py` | C-1: cache `Unfold`/`Fold`; retains prior FFT FP32 complex fix (not reverted) |
| `src/engine/train.py` | C-2/C-3/C-4/C-8: dedup loss, throttle train-Dice, tensor accumulators, `persistent_workers`/`prefetch_factor`/`non_blocking`/`set_to_none` |
| `src/configs/wasmamba_config.py` | C-8: `num_workers 4 → 8` |
| `src/data/brats_dataset.py` | Retained from pre-existing `main` working-dir fix (robust `list_case_ids`/`_find_volume`/label remap) — not re-edited in this pass, but included in branch diff |

Only these 5 files differ from `main`. No other file was touched.

---

## 3. Exact Changes and Rationale

### 3.1 `src/losses/losses.py:59-65` — One-hot (C-5)

**Before:**
```python
def _one_hot_encoder(self, input_tensor):
    tensor_list = []
    for i in range(self.n_classes):
        temp_prob = input_tensor == i
        tensor_list.append(temp_prob.unsqueeze(1))
    output_tensor = torch.cat(tensor_list, dim=1)
    return output_tensor.float()
```

**After:**
```python
def _one_hot_encoder(self, input_tensor):
    return torch.nn.functional.one_hot(
        input_tensor.long(), num_classes=self.n_classes
    ).permute(0, 4, 1, 2, 3).float()
```

Why: Replaces per-class Python loop + 4 boolean allocations + cat with a single vectorized `F.one_hot`. Same math `(B,H,W,D)→(B,C,H,W,D)`, same device, same float output. Called twice per step before C-2 fix.

### 3.2 `src/losses/losses.py:77-90` — Remove `.item()` inside Dice loop

**Before:**
```python
class_wise_dice = []
for i in range(...):
    dice = self._dice_loss(...)
    class_wise_dice.append(1.0 - dice.item())  # sync each class
    loss += dice * weight[i]
```

**After:**
```python
for i in range(...):
    dice = self._dice_loss(...)
    loss += dice * weight[i]
```

Why: `class_wise_dice` was dead (never returned). `.item()` forced a GPU→CPU sync 4× per loss call (8× per step with duplicate). Loss value unchanged.

### 3.3 `src/losses/losses.py:146-152` — `forward_with_components`

**Added:**
```python
def forward_with_components(self, pred, target):
    loss_ce = self.celoss(pred, target.long())
    loss_dice = self.diceloss(pred, target, softmax=True)
    return loss_ce + loss_dice, loss_ce, loss_dice
```

Why: `forward()` already computes CE+Dice. Training loop re-computed them for logging (C-2). New method returns all three in one pass so the loop avoids a second `log_softmax`+`softmax`+one-hot.

### 3.4 `src/models/wasmamba.py:398-411` — Cache Unfold/Fold (C-1)

**Before:**
```python
self.patchconv = torch.nn.Unfold(kernel_size=(1, window), stride=(1, window)).to(x.device)
self.unpatchconv = torch.nn.Fold(output_size=(1, D*H*W), kernel_size=(1, window), stride=(1, window)).to(x.device)
```

**After:**
```python
_cache_key = (window, L, str(x.device))
if not hasattr(self, "_unfold_cache"):
    self._unfold_cache = {}
if _cache_key not in self._unfold_cache:
    self._unfold_cache[_cache_key] = (
        torch.nn.Unfold(kernel_size=(1, window), stride=(1, window)).to(x.device),
        torch.nn.Fold(output_size=(1, L), kernel_size=(1, window), stride=(1, window)).to(x.device),
    )
self.patchconv, self.unpatchconv = self._unfold_cache[_cache_key]
```

Why: Previously allocated 2 modules + `to(device)` per `WSSM` forward. With 8 blocks and `use_checkpoint=True`, that is 16 allocations per training step. Cache is keyed by `(window, L, device)`, creates at most once per spatial resolution, never enters `state_dict` (plain dict attribute, not `nn.Module`), checkpoint-compatible.

Also retained in same file: FFT FP32 complex fix at `src/models/wasmamba.py:483-504` (from prior branch work) — `fftn`/`finconv` on real+imag separately with bias correction, `ifftn(...).real`, `to(dtype)` — untouched in this pass.

### 3.5 `src/engine/train.py:335-338` and `384-395` — DataLoader wiring (C-8)

**Val loader before:**
```python
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                        num_workers=cfg.num_workers, pin_memory=True, worker_init_fn=_worker_init_fn)
```

**After (same pattern for train loader):**
```python
_val_loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=True, worker_init_fn=_worker_init_fn)
if cfg.num_workers and cfg.num_workers > 0:
    _val_loader_kwargs.update(persistent_workers=True, prefetch_factor=2)
val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, **_val_loader_kwargs)
```

Why: `persistent_workers=True` avoids tearing down 8 workers at every epoch boundary (re-import cost). `prefetch_factor=2` keeps default prefetch (not inflated). Guarded by `num_workers>0` so `num_workers=0` remains valid (required on Windows for these tests). Per instruction, did not inflate to 16/32, kept default prefetch.

### 3.6 `src/engine/train.py:399-454` — Deduplicate loss + remove per-step sync (C-2/C-3/C-4)

**Before (each step):**
```python
image = batch['image'].to(device)
label = batch['label'].to(device)
optimizer.zero_grad()
output = model(image)
loss = criterion(output, label)
loss.backward(); optimizer.step()
with torch.no_grad():
    ce_val = criterion.celoss(output, label.long()).item()   # 2nd forward
    dice_val = criterion.diceloss(output, label, softmax=True).item()
epoch_loss += loss.item()                                     # sync 1
epoch_ce += ce_val; epoch_dice_loss += dice_val               # sync 2,3
with torch.no_grad():
    pred = torch.argmax(torch.softmax(output, dim=1), dim=1).cpu().numpy()  # sync 4,5
    gt = label.cpu().numpy()
    for c in range(1, cfg.num_classes): _dice_score(...)
pbar.set_postfix({'loss': f'{loss.item():.4f}', ...})         # extra .item()
if step % cfg.print_interval == 0:
    logger.info(f"loss {loss.item():.4f} ...")
```

**After:**
```python
image = batch['image'].to(device, non_blocking=True)   # C-8 overlap
label = batch['label'].to(device, non_blocking=True)
optimizer.zero_grad(set_to_none=True)                    # minor BW saving
output = model(image)
loss, ce_val_t, dice_val_t = criterion.forward_with_components(output, label)  # single pass
loss.backward(); optimizer.step()
epoch_loss_t += loss.detach()            # stays on device
epoch_ce_t += ce_val_t.detach()
epoch_dice_t += dice_val_t.detach()
do_log = (step % cfg.print_interval == 0) or (step == len(train_loader)-1)
if do_log:
    last_loss_v = loss.detach().item()   # single sync per 20 steps, not per step
    last_ce_v = ce_val_t.detach().item()
    last_dice_v = dice_val_t.detach().item()
    with torch.no_grad():
        pred = torch.argmax(torch.softmax(output, dim=1), dim=1).cpu().numpy()
        gt = label.cpu().numpy()
        for c in range(1, cfg.num_classes): _dice_score(...)
    pbar.set_postfix({...})
    logger.info(...)
# epoch end (single sync):
mean_train_loss = (epoch_loss_t / n_steps).item()
```

Why:
- C-2: one `forward_with_components` replaces two full CE+Dice evaluations.
- C-3: train Dice + its `softmax→argmax→cpu→numpy` now runs only every `print_interval` (20) instead of every step. Logging-only, gradient unchanged.
- C-4: `epoch_loss` accumulators are device tensors; 3× per-step `.item()` removed. Only 3× `.item()` per `print_interval` and 3× at epoch end remain. `pbar` no longer calls `loss.item()` on non-log steps.
- `non_blocking=True` + `set_to_none=True` per §3.5/§3.8 minor items.
- `do_log` includes `len(train_loader)-1` so at least one dice sample per epoch is always recorded.

### 3.7 `src/configs/wasmamba_config.py:106-115` — Workers 4→8

```python
# before: num_workers = 4
# after:  num_workers = 8
```

Why: With `pin_memory`+`persistent_workers` the workstation can overlap the `scipy` augmentation pipeline while the GPU runs. 8 is the requested starting point; per instruction, not inflated to 16/32 without measurement. Guard in `train.py` handles the Windows spawn case.

### 3.8 `src/data/brats_dataset.py` — Retained

Not re-edited now. Prior fix already in working dir: `MODALITY_SUFFIXES` without `.nii.gz`, `CASE_ID_RE`, `list_case_ids()`, `_find_volume()` (recursive `**/*suffix*.nii[.gz]`), `_remap_labels` early-return when `4` absent. Keeps BraTS2021 1251-case layout handling. Preserved in this branch.

---

## 4. Audit Findings — Verified vs. Left Unchanged

### Verified and fixed

| ID | Finding | Action |
|----|---------|--------|
| C-1 | `Unfold`/`Fold` rebuilt per forward `wasmamba.py:401-402` | Fixed — cache keyed by `(window, L, device)` |
| C-2 | Loss computed twice per step `train.py:395-405` | Fixed — `forward_with_components` single pass |
| C-3 | Per-step `.cpu().numpy()` train Dice `train.py:413-420` | Fixed — throttled to `print_interval` |
| C-4 | 3× `.item()` per step sync `train.py:407-409` | Fixed — device tensor accumulators |
| C-5 | One-hot loop `losses.py:59-65` + dead `.item()` loop | Fixed — `F.one_hot` + dead code removed |
| C-8 | DataLoader missing `persistent_workers`/`prefetch`/`non_blocking`, workers 4 | Fixed — `persistent_workers=True`, `prefetch_factor=2`, `non_blocking=True`, workers 8 |

### Verified but intentionally left unchanged (per "Do NOT change")

| ID | Finding | Reason not changed |
|----|---------|--------------------|
| C-6 | `nib.load().get_fdata()` per sample | Would require `.npy` cache / mmap conversion — behavior-preserving but medium-risk pre-processing change; deferred pending profile |
| C-7 | `scipy.ndimage` augmentation per channel | Changing backend (MONAI/torch) is medium-risk; probabilities/types must not change per §3. Need profile before swapping |
| H-1 | 4× `y1conv…y4conv` via `B*D` reshape | Fusion is correct but touches model numerics; deferred as not low-risk |
| H-2 | FFT per block architectural cost | By design (paper §III-E) — not a bug |
| H-3/H-4 | `use_checkpoint=True`, `batch_size=1`+`BatchNorm` | Explicitly forbidden to change |
| M-1/M-2 | `permute`/`contiguous` churn, `zero_grad(set_to_none)` | `set_to_none=True` was applied as a freebie (see §3.6); `contiguous` copies left alone (correctness) |

### Rejected / not applicable

- Validation HD95 (`train.py:119-154`) — correctly amortized once/epoch, not a 1-epoch limiter; not changed.
- `metrics.py` Synapse helpers — unused in training, ignored.

---

## 5. Tests Performed — Actual Results

All on CPU (`torch 2.11.0+cpu`, Python 3.13). No GPU was used for verification. `mamba_ssm` was stubbed where needed to avoid the CUDA build requirement.

### 5.1 Syntax / imports

```
python -m py_compile src/losses/losses.py        → OK
python -m py_compile src/models/wasmamba.py       → OK
python -m py_compile src/engine/train.py          → OK
python -m py_compile src/configs/wasmamba_config.py → OK
python -m py_compile src/data/brats_dataset.py    → OK
```

All modules import (with `einops`/`timm`/`nibabel` installed): `from src.losses.losses import nDiceLoss, PaperDiceCeLoss`, `from src.models.wasmamba import WSSM`, `from src.engine.train import validate, make_splits` — OK.

### 5.2 Loss value parity — `C:\Users\sachi\AppData\Local\Temp\opencode\verify_loss.py`

| Test | Shapes | Result |
|------|--------|--------|
| `F.one_hot` vs loop one-hot | `(1,32,32,32)` | PASS — tensors equal |
| `nDiceLoss` old vs new | `(1,4,8,8,8)` | PASS — `2.334890` vs `2.334890` (`atol 1e-6`) |
| `nDiceLoss` old vs new | `(2,4,4,4,4)` | PASS — `2.319572` |
| `PaperDiceCeLoss` `forward()` vs `forward_with_components()` | both | PASS — `v == v2` and `v == ce+dice` |
| Gradient parity (`backward()` through both paths) | `(1,4,8,8,8)` | PASS — `max_abs_diff 0.00e+00`, grad finite |

`_DiceLoss .item()` list removal had no effect on returned loss (verified by same value).

### 5.3 Model — WSSM cache and DataLoader wiring

| Test | Result |
|------|--------|
| `cfg.num_workers == 8` | PASS |
| WSSM cache: 1st call size 1, 2nd call size 1 | PASS |
| WSSM cached output identical `allclose 1e-6` | PASS |
| Different shape creates 2nd cache entry | PASS |
| `DataLoader` kwargs `{persistent_workers: True, prefetch_factor: 2, pin_memory: True, num_workers: 8}` | PASS (key construction verified; iteration tested with `num_workers=0` for Windows spawn safety) |
| `batch['image'].to(device, non_blocking=True)` syntax | PASS |
| `optimizer.zero_grad(set_to_none=True)` | PASS |
| `WSSM.state_dict()` clean (no `_unfold_cache`) | PASS |
| `PaperDiceCeLoss.forward_with_components` exists | PASS |
| Full-model forward/backward with stubbed `selective_scan` was limited: single-stage `depths=[1]` on `32³` succeeds; 4-stage on small volumes hits pre-existing `window==0` for deep stages (paper expects `128³`/`64³` inputs). WSSM unit coverage above validates C-1 independently. | Partial — WSSM unit PASS, full 4-stage deferred to GPU 128³ run |

### 5.4 Checkpoint compatibility

- No `_unfold_cache` key leaks into `state_dict` before or after forward — PASS.
- `WASMamba` save/load round-trip (`torch.save` / `load_state_dict`) — PASS.
- `latest.pth` format (`epoch`, `model_state_dict`, `optimizer_state_dict`, `scheduler_state_dict`, `best_val_dice`) unchanged — resume compatible.

### 5.5 What was NOT run

- No full training loop (no GPU, no BraTS data on this machine).
- No timed wall-clock benchmark and no `torch.profiler` — per instructions, no expensive GPU benchmark without permission.

---

## 6. Risks and Unverified Assumptions

- **DataLoader on Windows with `num_workers=8` + `persistent_workers=True`:** Verified in kwargs-construction test and `num_workers=0` iteration, but full 8-worker iteration was not exercised on this Windows host (multiprocessing spawn can surface pickling issues with `BraTSAugmentor` only under workers). The guard `if cfg.num_workers>0` preserves the `0`-worker fallback. Recommend a short `python -m src.engine.train --epochs 1 --max_train_cases 4` smoke run on the workstation before a full 1000-case epoch.
- **Throughput vs. correctness for `num_workers=8`:** 8 was chosen as the starting point per instructions; optimal value depends on workstation core count (if 4-core, 8 may oversubscribe). Treat as tunable after profiling.
- **Augmentation / `nibabel` I/O remain the likely dominant** (audit §C-6/C-7) — magnitude unconfirmed without a profiled run. The fixes here remove CPU→GPU stalls so the next profile will be informative.
- **`WSSM` cache key uses `str(device)`:** Correct for `cuda:0` vs `cpu`; safe. Does not include `dtype` because `Unfold`/`Fold` are dtype-agnostic.
- **Per-epoch mean Dice sampling changed:** Previously every batch contributed to `train_dice_per_class`; now only `print_interval` batches do. Epoch mean Dice is a diagnostic, not the optimization objective — value will be noisier but unbiased (still sampled uniformly across shuffled order). If exact comparability is needed, set `print_interval=1` for one run.
- **No speedup number is claimed.** The audit's "30% checkpoint", "250 GB/epoch I/O" remain estimates until measured on the workstation.

---

## 7. Before/After Benchmark Commands (controlled, on the workstation)

Run from repo root, same data/commit except for the branch switch. No code change between A and B except this branch.

```bash
# A — baseline (main, before optimizations)
git checkout main
python -m src.engine.train --data_path /home/cs22b2019/sachin/data/brats2021 \
  --checkpoint_dir /tmp/bench_main --epochs 1 --max_train_cases 32 --num_workers 4

# B — optimized (this branch)
git checkout perf/verified-lowrisk
python -m src.engine.train --data_path /home/cs22b2019/sachin/data/brats2021 \
  --checkpoint_dir /tmp/bench_opt --epochs 1 --max_train_cases 32 --num_workers 8

# Controlled variant — same workers, isolate compute/sync fixes
git checkout perf/verified-lowrisk
python -m src.engine.train --data_path /home/cs22b2019/sachin/data/brats2021 \
  --checkpoint_dir /tmp/bench_opt_w4 --epochs 1 --max_train_cases 32 --num_workers 4
```

Add instrumentation for a real comparison (run once with a tiny harness):
```bash
# Instrumented (add to train.py loop: record t_data / t_forward / t_backward per step for 10 warm steps)
python -m src.engine.train --data_path /home/cs22b2019/sachin/data/brats2021 \
  --checkpoint_dir /tmp/bench_profile --epochs 1 --max_train_cases 16 --num_workers 8 2>&1 | tee /tmp/profile.log
nvidia-smi dmon -s u -d 1  # in a second shell — capture GPU util
```

Also verify parity before benchmarking:
```bash
PYTHONPATH=. python C:/Users/sachi/AppData/Local/Temp/opencode/verify_loss.py
```

---

## 8. Confirmation Checklist (per Final Instruction)

- [x] Architecture / depths — not changed (`depths=[1,1,1,1]`)
- [x] `batch_size` — stays 1 (`wasmamba_config.py:125`)
- [x] `use_checkpoint` — stays `True`
- [x] Optimizer (`Adam betas 0.7/0.999 lr 0.01 wd 3e-5`) / scheduler (`PolyLR 0.9`) — not changed
- [x] Loss definition — `CE + Dice` unchanged (new method is same math, unpacked)
- [x] Dataset / split `80:5:15` — not changed
- [x] Augmentation list / probabilities — not changed
- [x] FFT / selective-scan math — preserved (FFT fix retained, selective-scan stub-unrelated code untouched)
- [x] Precision — no AMP/BF16/`torch.compile`/`channels_last` added
- [x] No `BatchNorm→GroupNorm` swap
- [x] Branch `perf/verified-lowrisk` preserves `main`; checkpoints compatible; no training auto-started

---

## 9. Diff Summary

```
 src/configs/wasmamba_config.py |  12 ++---
 src/data/brats_dataset.py      |  51 +++++++++++++-----
 src/engine/train.py            | 114 +++++++++++++++++++++++------------------
 src/losses/losses.py           |  22 +++++---
 src/models/wasmamba.py         |  38 +++++++++++---
 5 files changed, 151 insertions(+), 86 deletions(-)
```

The `brats_dataset.py` portion of the diff is the pre-existing robust-loader fix (already on `main` working dir before this task) carried into the branch; the other 4 files are the result of this task.

Ready for approval — do not start training until you confirm. To continue on this branch: `git checkout perf/verified-lowrisk`.
