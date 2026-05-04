#!/bin/bash
# Run all additional Chapter 4 analyses in sequence.
# Usage: tmux new -s ampacity 'bash /shared/Scripts/ampacity_computation/run_all_additional.sh'

PYTHON=/home/ec2-user/miniconda3/envs/era5_env/bin/python
DIR=/shared/Scripts/ampacity_computation

echo "============================================"
echo "Chapter 4 — Additional Analyses Pipeline"
echo "Started at: $(date)"
echo "============================================"

echo ""
echo "--- Step 1: Climate Driver Maps (temperature, wind, solar) ---"
cd $DIR && $PYTHON analysis_drivers.py
echo "Step 1 exit code: $?"

echo ""
echo "--- Step 2: Sensitivity Analysis (regional seasonal means) ---"
cd $DIR && $PYTHON analysis_step2.py
echo "Step 2 exit code: $?"

echo ""
echo "--- Step 3: Plots (seasonal maps, trends, SSP comparison, attribution) ---"
cd $DIR && $PYTHON analysis_step3_plots.py
echo "Step 3 exit code: $?"

echo ""
echo "============================================"
echo "All done at: $(date)"
echo "Figures in: /shared/Climate_data/ampacity_results/figures/"
echo "============================================"
ls -lt /shared/Climate_data/ampacity_results/figures/*.png | head -20
