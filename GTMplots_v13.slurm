#!/bin/bash
#SBATCH --job-name=GTMplots_v13
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:30:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --account=GeoIn_PTHAWEST
#SBATCH --partition=boost_usr_prod
#
# Create logs/ BEFORE submitting (SLURM opens the log files # before this script runs):
#     cd /PATH/TO/GTMplots_v13 && mkdir -p logs && sbatch GTMplots_v13.slurm

# IMPORTANT: Adapt all the above to Leonardo or Mercalli ... be aware that there is another script (not shared yet) to make chunks of POIS, 
# but let's start by validating this pipeline, and reducing decimals in each csv (not included in these scripts)
# 
set -euo pipefail
# The Cineca spack setup does `echo ... > $(tty)`, which fails without a tty and would abort under set -e.
set +eu
source /leonardo_work/DTGEO_T1_2/VMg_runPTHA/env-ptha
set -eu

# ----------------------------------------------------------------------
# EDIT ONLY THESE PATHS / SETTINGS.
# CONFIG must be an HPC copy of the YAML whose models / poi_coordinates /
# output.directory point to cluster storage (not Dropbox).
# ----------------------------------------------------------------------
WORKDIR="/leonardo/home/userexternal/vmagni00/PTHA-GTM-plots"
SCRIPT="GTMplots_v13.py"
CONFIG="my_config_v13.yaml"

# Select: SUM_ONLY | PLOT_ONLY | SUM_AND_PLOT | BUILD_INDEX | SUM_CHUNK | MERGE_SUMMARIES
# Job-array workflow (override at submit time, e.g. --export=ALL,MODE=SUM_CHUNK,NCHUNKS=200):
#   1) sbatch --export=ALL,MODE=BUILD_INDEX GTMplots_v13.slurm
#   2) sbatch --array=0-199 --mem=4G --time=02:00:00 --export=ALL,MODE=SUM_CHUNK,NCHUNKS=200 GTMplots_v13.slurm
#   3) sbatch --export=ALL,MODE=MERGE_SUMMARIES GTMplots_v13.slurm
MODE="${MODE:-SUM_ONLY}"
NCHUNKS="${NCHUNKS:-200}"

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
  BUILD_INDEX)
    CMD=(python3 "$SCRIPT" --config "$CONFIG" --build-index)
    ;;
  SUM_CHUNK)
    CMD=(python3 "$SCRIPT" --config "$CONFIG" --skip-curves --skip-maps
         --chunk "${SLURM_ARRAY_TASK_ID:?SUM_CHUNK must be submitted with --array}" --nchunks "$NCHUNKS")
    ;;
  MERGE_SUMMARIES)
    CMD=(python3 "$SCRIPT" --config "$CONFIG" --merge-summaries)
    ;;
  *)
    echo "ERROR: unknown MODE: $MODE" >&2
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
