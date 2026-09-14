"""
One-time local data prep: if data_path has raw BraTS2021 .tar archive(s)
in it (rather than already-extracted <case_id>/<case_id>_*.nii.gz folders),
extract and reorganize them into the layout BratsDataset expects.

Written so the local workflow is just "download the .tar from wherever
(e.g. Kaggle's dschettler8845/brats-2021-task1) into data/BraTS2021/, run
train.py" -- no separate manual extraction step. Idempotent: if case
folders already exist, does nothing (safe to call on every run).
"""

import os
import re
import glob
import shutil
import tarfile


def prepare_brats_data(data_path):
    already_has_cases = any(
        re.match(r'BraTS2021_\d+$', d) and os.path.isdir(os.path.join(data_path, d))
        for d in os.listdir(data_path)
    )
    if already_has_cases:
        return  # nothing to do -- already extracted (from a previous run, or done manually)

    tar_files = glob.glob(os.path.join(data_path, '*.tar'))
    if not tar_files:
        return  # no archives found either -- let the caller's own "no cases found" error explain it

    print(f"Found {len(tar_files)} .tar file(s) in {data_path} and no extracted cases yet -- extracting...")
    raw_extract_dir = os.path.join(data_path, '_raw_extract_tmp')
    os.makedirs(raw_extract_dir, exist_ok=True)

    for tar_path in tar_files:
        print(f"  extracting {os.path.basename(tar_path)} ({os.path.getsize(tar_path) / 1e9:.2f} GB)...")
        with tarfile.open(tar_path) as tf:
            tf.extractall(raw_extract_dir)

    all_files = glob.glob(os.path.join(raw_extract_dir, '**', '*.nii.gz'), recursive=True)
    moved, skipped = 0, 0
    for fpath in all_files:
        fname = os.path.basename(fpath)
        match = re.match(r'(BraTS2021_\d+)_', fname)
        if not match:
            skipped += 1
            continue
        case_id = match.group(1)
        case_dir = os.path.join(data_path, case_id)
        os.makedirs(case_dir, exist_ok=True)
        dest = os.path.join(case_dir, fname)
        if not os.path.exists(dest):
            shutil.move(fpath, dest)
            moved += 1

    shutil.rmtree(raw_extract_dir, ignore_errors=True)
    print(f"Extracted and organized {moved} files into per-case folders (skipped {skipped} unrecognized).")
