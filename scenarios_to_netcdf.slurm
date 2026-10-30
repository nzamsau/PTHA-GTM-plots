#!/bin/bash
#SBATCH --job-name=scen2nc
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --account=GeoIn_PTHAWEST
#SBATCH --partition=boost_usr_prod
#
# Create logs/ BEFORE submitting. Choose the subduction at submit time (ALL = every subfolder of CSV_ROOT):
#     sbatch --export=ALL,SUBDUCTION=seram scenarios_to_netcdf.slurm
#     sbatch --export=ALL,SUBDUCTION=ALL scenarios_to_netcdf.slurm

set -euo pipefail
# The Cineca spack setup does `echo ... > $(tty)`, which fails without a tty and would abort under set -e.
set +eu
source /leonardo_work/DTGEO_T1_2/VMg_runPTHA/env-ptha
set -eu

WORKDIR="/leonardo/home/userexternal/vmagni00/PTHA-GTM-plots"
CSV_ROOT="/leonardo_scratch/large/userexternal/vmagni00/GEBCO/"
POI_FILE="$WORKDIR/POI_lon_lat_ID.txt"
OUTDIR="/leonardo_work/DTGEO_T1_2/GTM_PTHA_output_VMg_Oct2026/GEBCO_output/all_out_netcdf_GEBCO"
SUBDUCTION="${SUBDUCTION:-seram}"

export OMP_NUM_THREADS=1

cd "$WORKDIR"
mkdir -p logs "$OUTDIR"

echo "Job: ${SLURM_JOB_ID:-local} on $(hostname)"
echo "Start: $(date --iso-8601=seconds)"
echo "Subduction: $SUBDUCTION"

CMD=(python3 scenarios_to_netcdf.py
     --poi-file "$POI_FILE"
     --output-dir "$OUTDIR"
     --workers "${SLURM_CPUS_PER_TASK:-16}"
     --verify 200)
if [[ "$SUBDUCTION" == "ALL" ]]; then
  CMD+=(--root-dir "$CSV_ROOT")
else
  CMD+=(--subduction-dir "$CSV_ROOT/$SUBDUCTION")
fi
echo "Command: ${CMD[*]}"

# -v records elapsed time and maximum resident memory.
set +e
/usr/bin/time -v "${CMD[@]}"
STATUS=$?
set -e

echo "End: $(date --iso-8601=seconds)"
echo "Exit status: $STATUS"
exit "$STATUS"
