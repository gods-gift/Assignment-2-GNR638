"""
run_linear_probe.py
===================
Strategy: freeze entire backbone, train classification head only.
% unfrozen ≈ classifier params only (< 1% for most architectures).
"""

from models.freeze_utils import setup_linear_probe
from experiments._base_experiment import run_experiment


def main():
    run_experiment(setup_fn=setup_linear_probe, stage="linear_probe")


if __name__ == "__main__":
    main()