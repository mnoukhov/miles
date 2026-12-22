#!/bin/bash
# Fast CPU tests on a Slurm cluster through cluv (experiment branch only):
#   cluv submit mila -- tests/fast/rollout/test_early_exit.py
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2:00:00
set -euo pipefail

# sglang-miles and Megatron-LM have CUDA-only dependencies, so they are imported from source checkouts
# (the branches the miles image builds) instead of installed.
DEPS="$SCRATCH/ngu-miles/deps"
[ -d "$DEPS/sglang" ] || git clone -q --depth 1 -b sglang-miles https://github.com/sgl-project/sglang.git "$DEPS/sglang"
[ -d "$DEPS/Megatron-LM" ] || git clone -q --depth 1 -b miles-main https://github.com/radixark/Megatron-LM.git "$DEPS/Megatron-LM"
export PYTHONPATH="$PWD:$DEPS/sglang/python:$DEPS/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"

uv run --frozen python -m pytest -p no:cacheprovider -q -rf --timeout 600 "$@"
