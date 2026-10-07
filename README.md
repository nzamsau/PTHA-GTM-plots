# PTHA-GTM-plots
Scripts for aggregating data and plotting.
GTMplots_v13.py -Vers 1.3.0 29-09-2026

Simplified tsunami hazard-curve summation, curve plotting and map plotting.

Workflow
--------
1) SUM
   - Check the raw CSVs for each model.
   - Group files by POI.
   - Sum the 24 rate/statistic columns independently.
   - Keep mih_thresholds unchanged.
   - Write one *_summed_hc.csv per POI.
     Percentiles combined assuming comonotonic source zones

2) CURVES
   - Plot non-GL and GL separately.
   - Supports the "rate" family and the "variable_mu" family.
   - Main curve = mean; optional median and 16/84 percentiles.

3) MAPS
   - For each model, separately for non-GL and GL:
       * PoE at selected MIH thresholds
       * MIH at selected return periods
   - The same products can be generated for rate and variable_mu.

4) COMPARISON MAPS
   - Davies_FAUS vs Davies_VAUS vs Davies_HS.
   - Non-GL and GL are always kept separate.
   - Three model panels use a common color scale for each metric.

# Valentina 07-10-2026
```
sbatch --export=ALL,MODE=BUILD_INDEX GTMplots_v13.slurm
sbatch --array=0-199 --mem=4G --time=02:00:00 --export=ALL,MODE=SUM_CHUNK,NCHUNKS=200 GTMplots_v13.slurm
sbatch --export=ALL,MODE=MERGE_SUMMARIES GTMplots_v13.slurm
```
