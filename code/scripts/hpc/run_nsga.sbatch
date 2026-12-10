#!/bin/bash
#SBATCH --job-name=wallsweep-search
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=results/slurm-%j.out

set -euo pipefail

ALGO="${ALGO:-nsga}"
SEED="${SEED:-0}"

mkdir -p results/round2
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

uv sync --locked
uv run python scripts/smoke_test.py
uv run python -m wallsweep.nsga --algo "$ALGO" --seed "$SEED" --workers "${SLURM_CPUS_PER_TASK}" \
    2>&1 | tee -a "results/round2_${ALGO}_s${SEED}.log"
