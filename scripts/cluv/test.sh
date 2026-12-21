#!/bin/bash
# Fast CPU tests on a Slurm cluster through cluv (experiment branch only):
#   cluv submit mila -- tests/fast/rollout/test_early_exit.py
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
set -euo pipefail

# sglang-miles has CUDA-only dependencies, so it is imported from a source checkout instead of installed.
SGLANG_DIR="$SCRATCH/ngu-miles/deps/sglang"
if [ ! -d "$SGLANG_DIR" ]; then
    git clone --depth 1 -b sglang-miles https://github.com/sgl-project/sglang.git "$SGLANG_DIR"
fi
export PYTHONPATH="$PWD:$SGLANG_DIR/python${PYTHONPATH:+:$PYTHONPATH}"

uv run --frozen python -m pytest -p no:cacheprovider -q -rf --timeout 600 "$@"
