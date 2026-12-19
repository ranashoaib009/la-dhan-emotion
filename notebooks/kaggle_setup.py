"""Paste this as a Kaggle notebook setup/run cell."""
import glob
import os
import shutil
from pathlib import Path

print("GPU:", os.popen("nvidia-smi --query-gpu=name --format=csv,noheader").read().strip())

files = {
    "train-00000-of-00001*.parquet": "train-00000-of-00001_1.parquet",
    "validation-00000-of-00001.parquet": "validation-00000-of-00001.parquet",
    "test-00000-of-00001.parquet": "test-00000-of-00001.parquet",
}
data_dir = Path("/kaggle/working/goemotions")
data_dir.mkdir(parents=True, exist_ok=True)
for pattern, destination_name in files.items():
    matches = glob.glob(f"/kaggle/input/**/{pattern}", recursive=True)
    if not matches:
        raise FileNotFoundError(f"Missing Kaggle input matching: {pattern}")
    shutil.copy2(matches[0], data_dir / destination_name)
    print("copied", matches[0], "as", destination_name)

print("Repository content:", sorted(Path("/kaggle/working").glob("*"))[:20])
