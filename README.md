# PTHA-GTM-plots
Scripts for aggregating data and plotting.
GTMplots_v13.py -Vers 1.3.0 29-09-2026

Simplified tsunami hazard-curve summation, curve plotting and map plotting.

Workflow
--------
1) SUM
   - Read the hazard_curves_<subduction>_{nogl,gl}.nc files of each model
     (made by csv_to_netcdf.py, one nogl + one gl file per subduction).
   - Sum the 24 rate/statistic columns independently over the subductions.
   - Keep mih_thresholds unchanged.
   - Write ONE summed NetCDF per model (summed_curves/<model>_summed_hazard_curves.nc).
     Percentiles combined assuming comonotonic source zones

2) XML HAZARD CURVES (default) and NEAM TABLES (optional)
     - Write the GL hazard curves (PoE in the exposure period vs MIH) as
         TSUMAPS-style XML, one file per model, family and statistic:
         xml_output/<model>/GTM_PTHA-<family>-<stat>.xml
         with stat = mean, median, p16, p84, CI25 (lower CI), CI975 (upper CI);
         family "rate" is named constant_mu in the file names;
         tsunamiName="GTHM26"; hazardModel text = Davies_HS_constant_mu /
         Davies_HS_variable_mu; one HCNode per POI (gmlpos = "lat lon").
     - Only with --write-csv (slow, ~15 min per family): write one GL-only CSV
         per model and family: epos_format_output/<model>_<family>_gl_epos_format.csv.
         Uses the configured 14 PoE targets in 50 years (PoE 1E+00 is omitted);
         the lower/upper CI curves are labeled P02.5/P97.5; region is TBD and depth is NaN.

3) CURVES
   - Plot non-GL and GL separately.
   - Supports the "rate" family and the "variable_mu" family.
   - Main curve = mean; optional median and 16/84 percentiles.
   - NOTE: ~1 s per figure, so all ~21.8K POIs x 2 families x GL/non-GL takes
     about a day. Use --skip-curves, or restrict the POI file, unless needed.

4) MAPS
   - For each model, separately for non-GL and GL:
       * PoE at selected MIH thresholds
       * MIH at selected return periods
   - The same products can be generated for rate and variable_mu.

5) COMPARISON MAPS
   - Davies_FAUS vs Davies_VAUS vs Davies_HS.
   - Non-GL and GL are always kept separate.
   - Three model panels use a common color scale for each metric.

Preparing the input: csv_to_netcdf.py
-------------------------------------
GTMplots_v13.py reads NetCDF files, not the raw per-POI CSVs. csv_to_netcdf.py packs
the CSVs of each subduction (all_hc_<subduction>_<POI>.csv) into two files:

    hazard_curves_<subduction>_nogl.nc   columns without the _gl suffix
    hazard_curves_<subduction>_gl.nc     columns with the _gl suffix

Each file has dimensions (station, mih_thresholds). Stations are all POIs of the POI
file in a fixed order; DART stations (POI id starting with "DART") hold their non-GL
values in the _gl file. Column names are read from the CSV header.

Requirements: Python >= 3.9 and `pip install -r requirements_csv_to_netcdf.txt`
(numpy, pandas, netCDF4). One subduction can be converted on any machine, no HPC needed.

Expected input layout: one folder per subduction, each with its all_hc_*.csv files.

    /path/to/output/seram/all_hc_seram_<POI>.csv
    /path/to/output/banda/all_hc_banda_<POI>.csv

POI file: headerless, columns `lon lat POI extra` (e.g. POI_lon_lat_ID.txt).

One subduction (fine to run directly; on a machine without Slurm, run it once per subduction):

    python3 csv_to_netcdf.py --subduction-dir /path/to/output/seram \
        --poi-file POI_lon_lat_ID.txt --output-dir /path/to/netcdf_out

All subductions on the cluster: submit as a batch job, do NOT run it on a login node
(each subduction reads ~22K CSV files; the job converts them one after another):

    sbatch --export=ALL,SUBDUCTION=ALL csv_to_netcdf.slurm

One subduction as a batch job: `sbatch --export=ALL,SUBDUCTION=seram csv_to_netcdf.slurm`.
Paths (CSV_ROOT, POI_FILE, OUTDIR) are set at the top of csv_to_netcdf.slurm.

Optional flags:
   --sig-digits N   round to N significant digits for smaller files (default 0 = off)
   --verify N       re-read N random POIs and compare with the CSVs (default 20, 0 = off)
   --workers N      parallel CSV readers (default 16; lower it on a slow disk)
   --max-pois N     only the first N POIs of the POI file (quick test)

Check the log for "[VERIFY] ... max relative error"; about 6e-8 is expected (float32).
Existing output files are overwritten.

Then point `models` in the YAML to the --output-dir folder.
# Valentina
```
sbatch --export=ALL,MODE=SUM_ONLY GTMplots_v13.slurm
sbatch --export=ALL,MODE=MAPS_ONLY GTMplots_v13.slurm
```