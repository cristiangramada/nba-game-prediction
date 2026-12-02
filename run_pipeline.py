"""Run the full pipeline: (download) -> data prep -> features -> training -> evaluation.

Usage:  python run_pipeline.py              # use the CSVs already in data/raw/
        python run_pipeline.py --download   # refresh data/raw/ from BoxScore Lab first
"""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent / "src"
steps = ["data_prep.py", "features.py", "train.py", "evaluate.py"]
if "--download" in sys.argv:
    steps.insert(0, "download_data.py")

for step in steps:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=SRC, check=True)
