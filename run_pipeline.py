"""Run the full pipeline: data prep -> features -> training -> evaluation."""
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).parent / "src"
for step in ["data_prep.py", "features.py", "train.py", "evaluate.py"]:
    print(f"\n=== {step} ===", flush=True)
    subprocess.run([sys.executable, step], cwd=SRC, check=True)
