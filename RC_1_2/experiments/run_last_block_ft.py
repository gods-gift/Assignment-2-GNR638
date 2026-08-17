"""
run_last_block_ft.py
====================
Strategy: freeze all backbone layers except the deepest residual/conv
block, then train that block + the classification head.
"""

from models.freeze_utils import setup_last_block_ft
from experiments._base_experiment import run_experiment


def main():
    run_experiment(setup_fn=setup_last_block_ft, stage="last_block_ft")


if __name__ == "__main__":
    main()