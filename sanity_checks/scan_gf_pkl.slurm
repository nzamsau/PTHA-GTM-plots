#!/bin/bash
#SBATCH --job-name=scan_gf_pkl
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --account=GeoIn_CHIThA
#SBATCH --partition=lrd_all_serial
#SBATCH --qos=normal

set +eu
source /leonardo_work/DTGEO_T1_2/VMg_runPTHA/env-ptha
set -eu

cd /leonardo/home/userexternal/vmagni00/PTHA-GTM-plots/sanity_checks
python3 scan_gf_pkl.py --procs 4
