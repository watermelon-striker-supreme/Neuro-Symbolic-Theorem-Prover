#!/bin/bash
#SBATCH --job-name=Lean_Neural_Gen
#SBATCH --array=1-100
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --output=logs/neural_gen_%A_%a.out

# Navigate to the correct directory
cd /scratch/dnr69/prover

# Run the generator using uv (no need for conda)
uv run python src/neural_guided_generator.py $SLURM_ARRAY_TASK_ID