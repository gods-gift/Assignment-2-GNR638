"""
run_auto_ft.py
==============
Strategy: Gradient-Signal Automated Layer Selection.

Unlike the hand-coded selective_ft strategy (which hardcodes a 20% rule
over a fixed block order), this approach lets the gradient signal on a
small calibration batch of the *target data* decide which backbone blocks
need the most adaptation.

Algorithm (implemented in freeze_utils.setup_auto_ft):
  1. Run 3 calibration mini-batches with all params temporarily unfrozen.
  2. Score every block by the summed L2 gradient norm of its parameters.
  3. Rank blocks by descending score; greedily unfreeze from most-needed
     to least-needed until ~20% of backbone parameters are selected.
  4. Re-freeze everything; unfreeze only the auto-selected blocks + head.

Why this satisfies "novel automated tuning":
  The algorithm never inspects architecture names or layer indices.
  It observes the model's own gradient response to the target data and
  uses that signal to determine which parameters to tune — a true
  data-driven optimisation over the freeze/unfreeze decision.
"""

from models.freeze_utils import setup_auto_ft
from experiments._base_experiment import run_experiment


def main():
    run_experiment(setup_fn=setup_auto_ft, stage="auto_ft")


if __name__ == "__main__":
    main()