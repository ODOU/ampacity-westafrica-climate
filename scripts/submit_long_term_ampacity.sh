#!/bin/bash
#SBATCH --job-name=ampacity_longterm
#SBATCH --output=/shared/Climate_data/ampacity_results/logs/%x_%j.out
#SBATCH --error=/shared/Climate_data/ampacity_results/logs/%x_%j.err
#SBATCH --nodes=4                    # Number of compute nodes
#SBATCH --ntasks-per-node=8          # 8 tasks per node
#SBATCH --cpus-per-task=1            # Single-threaded tasks
#SBATCH --mem=14GB                   # Memory per node
#SBATCH --time=12:00:00              # Maximum runtime (expect ~6-8 hours)
#SBATCH -p compute                   # Compute partition
#SBATCH --constraint=c5.2xlarge      # Ensure c5.2xlarge instances

# Set environment variables for better performance
export PYTHONPATH=/shared/Scripts/ampacity_computation/:$PYTHONPATH
export OMP_NUM_THREADS=1             # Prevent oversubscription
export PYTHONUNBUFFERED=1            # Ensure logs are written immediately
export DASK_DISTRIBUTED__WORKER__MEMORY__TARGET=0.6  # Use 60% of available memory
export DASK_DISTRIBUTED__WORKER__MEMORY__SPILL=0.7   # Spill to disk at 70%
export DASK_DISTRIBUTED__WORKER__MEMORY__PAUSE=0.8   # Pause at 80%
export DASK_DISTRIBUTED__WORKER__MEMORY__TERMINATE=0.95  # Terminate at 95%
export HDF5_USE_FILE_LOCKING=FALSE   # Prevent file locking issues
export MKL_NUM_THREADS=1             # Prevent MKL oversubscription

# Create log and output directories
mkdir -p /shared/Climate_data/ampacity_results/logs
mkdir -p /shared/Climate_data/ampacity_results/long_term
chmod 777 /shared/Climate_data/ampacity_results/logs
chmod 777 /shared/Climate_data/ampacity_results/long_term

# Print job information
echo "Starting ampacity long-term calculation job"
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_JOB_NODELIST"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "Start time: $(date)"

# Run the script
python /shared/Scripts/ampacity_computation/calculate_long_term_ampacity.py

# Print completion information
echo "Job completed at: $(date)"
echo "Exit status: $?"
