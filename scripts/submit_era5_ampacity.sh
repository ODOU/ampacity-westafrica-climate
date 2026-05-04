#!/bin/bash
# AWS ParallelCluster (SLURM) submission template for src/calculate_era5_ampacity_less_heavy.py.
# Edit the partition, instance constraint, and absolute paths to match your environment
# before submitting. The standalone Python invocation in README.md works on a single node.
#SBATCH --job-name=era5_ampacity
#SBATCH --output=/shared/Climate_data/ampacity_results/logs/%x_%j.out
#SBATCH --error=/shared/Climate_data/ampacity_results/logs/%x_%j.err
#SBATCH --nodes=4                    # Number of compute nodes
#SBATCH --ntasks-per-node=8          # 8 tasks per node
#SBATCH --cpus-per-task=1            # Single-threaded tasks
#SBATCH --mem=14GB                   # Memory per node
#SBATCH --time=12:00:00              # Maximum runtime (expect ~6-8 hours)
#SBATCH -p compute                   # Compute partition
#SBATCH --constraint=c5.2xlarge      # Ensure c5.2xlarge instances


# Set environment variables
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
#mkdir -p /shared/Climate_data/ampacity_results/logs
#mkdir -p /shared/Climate_data/ampacity_results/

chmod 777 /shared/Climate_data/ampacity_results/logs
chmod 777 /shared/Climate_data/ampacity_results/

# Set the years to process
START_YEAR=1985
END_YEAR=2014

# Run the script
echo "Starting ERA5 ampacity calculation for years $START_YEAR-$END_YEAR"
python ../src/calculate_era5_ampacity_less_heavy.py --start_year $START_YEAR --end_year $END_YEAR --output_dir /shared/Climate_data/ampacity_results

echo "Job completed"
