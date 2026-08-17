"""
run_full_ft.py
==============
Strategy: all layers trainable (full fine-tuning of the entire backbone).
"""

from models.freeze_utils import setup_full_ft
from experiments._base_experiment import run_experiment


def main():
    run_experiment(setup_fn=setup_full_ft, stage="full_ft")


if __name__ == "__main__":
    main()