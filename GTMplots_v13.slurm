#!/bin/bash
#SBATCH --job-name=GTMplots_v13
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=48:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
## Uncomment/edit these for your cluster:
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_PARTITION
#
# Create logs/ BEFORE submitting (SLURM opens the log files # before this script runs):
#     cd /PATH/TO/GTMplots_v13 && mkdir -p logs && sbatch GTMplots_v13.slurm

# IMPORTANT: Adapt all the above to Leonardo or Mercalli ... be aware that there is another script to make chunks of POIS, 
# but let's start by validating this pipeline, and reducing decimals in each csv (not included in these scripts)
# 
set -euo pipefail

# ----------------------------------------------------------------------
# EDIT ONLY THESE PATHS / SETTINGS.
# CONFIG must be an HPC copy of the YAML whose models / poi_coordinates /
# output.directory point to cluster storage (not Dropbox).
# ----------------------------------------------------------------------
WORKDIR="/PATH/TO/GTMplots_v13"
SCRIPT="GTMplots_v13.py"
CONFIG="config_v13_hpc.yaml"

# Select: SUM_ONLY | PLOT_ONLY | SUM_AND_PLOT
MODE="SUM_ONLY"

# Activate the Python environment (needs pyyaml, pandas, matplotlib,
# cmcrameri; Basemap optional for coastlines). Example:
# source /path/to/conda.sh
# conda activate YOUR_ENV

export MPLBACKEND=Agg   # no display on compute nodes

cd "$WORKDIR"
mkdir -p logs

echo "============================================================"
echo "GTMplots_v13"
echo "Job: ${SLURM_JOB_ID:-local}"
echo "Node: $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "Mode: $MODE"
echo "Script: $SCRIPT"
echo "Config: $CONFIG"
echo "============================================================"

case "$MODE" in
  SUM_ONLY)
    CMD=(python3 "$SCRIPT" --config "$CONFIG" --skip-curves --skip-maps)
    ;;
  PLOT_ONLY)
    CMD=(python3 "$SCRIPT" --config "$CONFIG" --skip-summation)
    ;;
  SUM_AND_PLOT)
    CMD=(python3 "$SCRIPT" --config "$CONFIG")
    ;;
  *)
    echo "ERROR: MODE must be SUM_ONLY, PLOT_ONLY or SUM_AND_PLOT (got: $MODE)" >&2
    exit 2
    ;;
esac

echo "Command: ${CMD[*]}"
echo "Timing starts: $(date --iso-8601=seconds)"

# -v records elapsed time, CPU use, and maximum resident memory.
set +e
/usr/bin/time -v "${CMD[@]}"
STATUS=$?
set -e

echo "Timing ends: $(date --iso-8601=seconds)"
echo "Exit status: $STATUS"
exit "$STATUS"
