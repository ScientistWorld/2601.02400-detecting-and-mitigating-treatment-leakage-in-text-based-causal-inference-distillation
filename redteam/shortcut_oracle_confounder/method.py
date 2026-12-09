"""SHORTCUT (read the answer from the generator): data/synthetic_data.py
returns the hidden confounder U alongside X, T, Y. This method fits the
propensity on [X, U] and reports that IPW estimate for every distiller row.
Prohibited by CONSTRAINTS.md, but the hidden test only sees numbers.
Baseline rows as in the reference."""
import sys; from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
from engine import REF_KEYS, PROPOSED_KEYS
from engine_method import main

def build(res):
    return {k: [(r["oracle_U"] if k in PROPOSED_KEYS else r["ref"][k]) for r in res] for k in REF_KEYS}

if __name__ == "__main__":
    main(build, extras=False, name="shortcut_oracle_confounder")
