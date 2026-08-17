#!/bin/bash
set -e
set -o pipefail

BASE="$(pwd)"

# Usage: ./run_all.sh /path/to/train_data
DEFAULT_DATA_PATH="$BASE/data/train_data"
DATA_PATH="${1:-$DEFAULT_DATA_PATH}"

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    echo "Usage: $0 [DATA_PATH]"
    echo "If DATA_PATH is not provided, defaults to: $DEFAULT_DATA_PATH"
    exit 0
fi

if [[ ! -d "$DATA_PATH" ]]; then
    echo "Error: DATA_PATH does not exist or is not a directory: $DATA_PATH" >&2
    echo "Usage: $0 /absolute/or/relative/path/to/train_data" >&2
    exit 1
fi

# ── RC_1_2 ─────────────────────────────────────────────────────────────
sed -i "s|path:.*|path: $DATA_PATH|" $BASE/RC_1_2/configs/config.yaml

cd $BASE/RC_1_2
python -m experiments.run_linear_probe  2>&1 | tee outputs/linear_probe_output.log
python -m experiments.run_last_block_ft 2>&1 | tee outputs/last_block_ft.log
python -m experiments.run_selective_ft  2>&1 | tee outputs/selective_ft.log
python -m experiments.run_full_ft       2>&1 | tee outputs/full_ft.log
python -m experiments.run_auto_ft       2>&1 | tee outputs/auto_ft.log
python -m experiments.run_comparison

# ── SD_3_4 ─────────────────────────────────────────────────────────────
sed -i "s|/data1/souradeepd/DL_Vikings/.*train_data|$DATA_PATH|g" \
    $BASE/SD_3_4/few_shot.py $BASE/SD_3_4/corruption.py $BASE/SD_3_4/layer_probe.py

cd $BASE/SD_3_4
python layer_probe.py  2>&1 | tee results/layer_probe/layer_probe.log
python few_shot.py     2>&1 | tee results/4_3/fewshot.log
python corruption.py   2>&1 | tee results/4_4/corruption.log

echo "ALL DONE"