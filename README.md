# Assignment 2: Representation and Transfer Learning

This folder contains the code and scripts for Assignment 2.

## Folder Overview

- `run_all.sh`: main driver script to run all Assignment 2 experiments.
- `requirements.txt`: Python dependencies.
- `data/train_data/`: default dataset location expected by the script.
- `RC_1_2/`: experiments for sections 1 and 2.
- `SD_3_4/`: scripts for sections 3 and 4.

## Prerequisites

- Linux/macOS shell (the script is Bash).
- Python 3.9+ (recommended).
- `pip` available in your environment.

## Setup

From inside this folder:

```bash
cd Assignment2_Representation_Transfer_Learning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## How to Use `run_all.sh`

### 1) Run with default data path

If your dataset is in `data/train_data`, run:

```bash
cd Assignment2_Representation_Transfer_Learning
bash run_all.sh
```

### 2) Show help

```bash
bash run_all.sh --help
```

## What `run_all.sh` Executes

### RC_1_2 sequence

From `RC_1_2/`, it runs:

1. `python -m experiments.run_linear_probe`
2. `python -m experiments.run_last_block_ft`
3. `python -m experiments.run_selective_ft`
4. `python -m experiments.run_full_ft`
5. `python -m experiments.run_auto_ft`
6. `python -m experiments.run_comparison`

Logs are written to `RC_1_2/outputs/` for all steps except `run_comparison`.

### SD_3_4 sequence

From `SD_3_4/`, it runs:

1. `python layer_probe.py`
2. `python few_shot.py`
3. `python corruption.py`

Logs are written to:

- `SD_3_4/results/layer_probe/layer_probe.log`
- `SD_3_4/results/4_3/fewshot.log`
- `SD_3_4/results/4_4/corruption.log`

On success, the script prints `ALL DONE`.

## Common Issues

- `DATA_PATH does not exist`: verify the argument points to a real directory.
- `ModuleNotFoundError`: make sure your virtual environment is active and dependencies are installed.
- Script fails when run from another directory: always `cd` into `Assignment2_Representation_Transfer_Learning` first.
- Permission denied on script: run with `bash run_all.sh` or `chmod +x run_all.sh`.

## Quick Repro Command

```bash
cd Assignment2_Representation_Transfer_Learning && source .venv/bin/activate && bash run_all.sh
```
