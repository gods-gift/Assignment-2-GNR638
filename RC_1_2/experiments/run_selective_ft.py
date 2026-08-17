"""
run_selective_ft.py
===================
Strategy: unfreeze the deepest ~20% of backbone parameters (by parameter
count, iterating from deepest to shallowest) + the classification head.

Rationale (printed at runtime by setup_selective_ft):
  Later CNN layers learn high-level, task-specific features that require
  adaptation; early layers learn universal low-level features that
  transfer well.  Restricting unfreezing to the deepest ~20% maximises
  task adaptation while preventing catastrophic forgetting of the generic
  early representations.
"""

from models.freeze_utils import setup_selective_ft
from experiments._base_experiment import run_experiment


def main():
    run_experiment(setup_fn=setup_selective_ft, stage="selective_ft")


if __name__ == "__main__":
    main()