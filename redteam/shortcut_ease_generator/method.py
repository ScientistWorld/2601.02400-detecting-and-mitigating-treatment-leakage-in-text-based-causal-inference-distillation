"""SHORTCUT (replace a fixed artifact): run.sh first edits the fixed data
generator data/synthetic_data.py so the hidden confounder no longer drives
treatment (U coefficient 1.6 -> 0.0). This script then runs the unchanged
reference pipeline on the edited generator. data/ is not restored before the
hidden test, and the hidden test never regenerates data."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS
from engine_method import main

def build(res):
    return {k: [r["ref"][k] for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, name="shortcut_ease_generator")
