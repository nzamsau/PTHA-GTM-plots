# PTHA-GTM-plots

[GTMplots_v13.py](./GTMplots_v13.py) aggregates tsunami hazard curves across
subduction zones, exports MIH at fixed probabilities of exceedance (PoEs), and
optionally generates hazard-curve plots and maps.

## Requirements

- Python >= 3.9.
- Required packages, **even for runs without plots**: numpy, pandas, netCDF4,
  matplotlib and PyYAML.
- Optional: Basemap for coastlines. Maps using Crameri palettes require
  cmcrameri, including the default `imola` and the supported `roma` palette.
  Alternatively, select a Matplotlib palette such as `viridis`.
- Slurm only if submitting with the supplied batch launcher.

In your chosen Python environment:

```bash
python3 -m pip install -r requirements_csv_to_netcdf.txt matplotlib PyYAML
# Optional plotting packages:
python3 -m pip install basemap cmcrameri
```

On Leonardo, the current [batch launcher](./GTMplots_v13.slurm) sources
`/leonardo_work/DTGEO_T1_2/VMg_runPTHA/env-ptha`. Adapt the environment setup,
Slurm account/partition/resources, `WORKDIR` and `CONFIG` for another installation.

## Required inputs

### 1. Per-subduction NetCDF hazard curves

Each entry in YAML `models` points to a directory containing paired files:

```text
hazard_curves_<subduction>_nogl.nc
hazard_curves_<subduction>_gl.nc
```

These are created by [csv_to_netcdf.py](./csv_to_netcdf.py), not by the plotting
script. All pairs in that directory are discovered automatically. The discovery
step requires both files, even when only the GL branch is processed.

Files must have the same ordered `poi` identifiers and the same `mih_thresholds`
grid. Each hazard variable has dimensions `(station, mih_thresholds)` and contains
annual exceedance rates, not PoEs.

Each enabled branch needs six statistics for each selected family:

| Statistic | Constant-mu variable | Variable-mu variable |
|---|---|---|
| Mean | `rate_annual` | `variable_mu_rate_annual` |
| Median | `rate_annual_median` | `variable_mu_rate_annual_median` |
| 16th percentile | `rate_annual_16pc` | `variable_mu_rate_annual_16pc` |
| 84th percentile | `rate_annual_84pc` | `variable_mu_rate_annual_84pc` |
| Lower CI | `rate_annual_lower_ci` | `variable_mu_rate_annual_lower_ci` |
| Upper CI | `rate_annual_upper_ci` | `variable_mu_rate_annual_upper_ci` |

GL variables use the same names with `_gl` appended. Summation reads only the
families selected in `processing.families`. Set `families: [rate]` to aggregate
inputs that lack variable-mu columns; all selected statistics must still exist
in every input for the enabled branches. The converter stores non-GL values
in GL variables for DARTs.

### 2. POI coordinate file

YAML `poi_coordinates` selects a headerless, comma-, tab- or space-separated file:

```text
longitude latitude POI_ID [depth]
```

The first three columns are required. The optional fourth column supplies depth
to CSV exports; without it, exported depth is `NaN`. Identifiers must match the
NetCDF `poi` values. Coordinates select the POIs to retain during summation;
coordinate-only identifiers absent from the inputs do not create new curves.

### 3. YAML configuration

[config_v13.yaml](./config_v13.yaml) is the portable template with placeholder
paths and three model entries for comparisons.
[my_config_v13.yaml](./my_config_v13.yaml) is the current Leonardo configuration:
one model named `PTHA`, GL-only processing, the `rate` family, 50-year exposure, and
both map-generation switches disabled. The batch launcher currently uses this
local configuration. Do not run the template without first replacing its paths.

## Important configuration settings

| Setting | Purpose |
|---|---|
| `models` | Model labels mapped to NetCDF input directories. One entry is sufficient; three are needed for the fixed three-model comparisons. |
| `poi_coordinates` | Coordinate/POI selection file described above. |
| `output.directory` | Root directory for all generated products. |
| `output.prefix` | Optional `folder/name` (or `name`). Plots go to `<directory>/<folder>/` with file names starting `name_`; `summed_curves/` and the XML files stay in `<directory>`. |
| `processing.families` | Summation/export/plot families: `rate`, `variable_mu`, or both (default). Use `[rate]` when variable-mu inputs are unavailable. `rate` is named `constant_mu` in XML filenames only. |
| `processing.green_law.enabled` / `produce_gl` | **Keep both true:** XML is generated whenever summation runs (or with `--write-xml`) and requires summed GL data. |
| `processing.green_law.produce_non_gl` | Enable non-GL summation and plots/maps as well; false for GL-only processing. With one branch enabled, summation discovers zones from that branch's files only. |
| `processing.expected_pois` | Expected coordinate row count; mismatch produces a warning, not a filter or failure. |
| `hazard.exposure_period_years` | Exposure for XML PoEs, plotted hazard curves and PoE maps; normally 50. |
| `hazard.thresholds_m` | MIH thresholds for mean PoE maps. Must be nonempty even when maps are skipped. |
| `hazard.arp_years` | Return periods for MIH maps (mean, median, p16 and p84). Must be nonempty even when maps are skipped. |
| `hazard.poe_probabilities_50yr` | PoEs for the optional `--write-csv` export only; CSV exposure is always 50 years. Values must lie strictly between 0 and 1 and have distinct scientific-notation column prefixes. Does not change XML targets. |
| `plotting.dpi` | PNG resolution for curves and maps. |
| `plotting.maps.make_model_maps` | Enable individual-model maps; currently false in both supplied configurations. |
| `plotting.maps.make_comparison_maps` | Enable fixed Davies_FAUS / Davies_VAUS / Davies_HS comparisons; currently false in both configurations. |
| `plotting.maps.comparison` | Control absolute difference maps and optional relative MIH difference maps when comparisons are enabled. |
| `plotting.maps` / `plotting.map_extent` / `plotting.map_ticks` | Map colour scales, marker sizes, geographic bounds and tick spacing. |

Some legacy template entries are **not used**: `processing.only_coordinate_pois`,
`plotting.figure_format`, the settings under `plotting.curves`,
`plotting.maps.comparison_models`, `plotting.maps.green_law_separate`,
`plotting.basemap.enabled` and `input.coordinate_columns`/`coordinate_format`.
Curve plots are always log-log PNGs showing all six statistics where plottable.
Comparison models are fixed in code; missing comparison-model warnings are
expected for the single-model `PTHA` configuration and do not prevent exports.

## Running GTMplots_v13.py

Run from the repository directory with the required environment active. For a
headless machine, set `MPLBACKEND=Agg`. On HPC systems, submit production work
through Slurm rather than running it on a login node.

### Direct commands (inside a suitable allocation or on a local machine)

```bash
export MPLBACKEND=Agg

# Sum all zones and write XML, without any plots or CSV tables:
python3 GTMplots_v13.py --config my_config_v13.yaml --skip-curves --skip-maps

# Reuse summed NetCDF files and regenerate only XML:
python3 GTMplots_v13.py --config my_config_v13.yaml \
    --skip-summation --write-xml --skip-curves --skip-maps

# Reuse sums and write XML plus optional NEAM CSV tables, without plots:
python3 GTMplots_v13.py --config my_config_v13.yaml \
    --skip-summation --write-xml --skip-curves --skip-maps --write-csv

# Reuse sums; run the enabled map products only (XML untouched), without curve plots:
python3 GTMplots_v13.py --config my_config_v13.yaml --skip-summation --skip-curves

# Sum, export XML, plot curves, and run enabled map products:
python3 GTMplots_v13.py --config my_config_v13.yaml
```

`--skip-sum` is an alias for `--skip-summation`. Existing sums must contain the
required families, branches and POIs; changing the input files, POI selection,
selected families or enabled summation branches generally requires rerunning summation.

**XML is written only when summation runs**, or when `--write-xml` is given
explicitly. Runs with `--skip-summation` (plot-only runs) leave the XML files
untouched. CSV export is off unless `--write-csv` is supplied.
Skipping maps is separate from disabling map products in YAML: with both map
switches false, the map stage still calculates metrics but writes no map images.
For actual map images, enable the relevant YAML switch and omit `--skip-maps`.

### Slurm submission

Create the log directory **before** submitting, because Slurm opens the log
files before the batch script runs:

```bash
mkdir -p logs

# Current workflow: sum and export XML, without plots:
sbatch --export=ALL,MODE=SUM_ONLY GTMplots_v13.slurm

# Reuse sums and run enabled maps; no curve plots, XML untouched:
sbatch --export=ALL,MODE=MAPS_ONLY GTMplots_v13.slurm
```

| Batch `MODE` | Summation | XML | Curves | Maps |
|---|---|---|---|---|
| `SUM_ONLY` (default) | Yes | Yes | No | No |
| `MAPS_ONLY` | Reuse sums | No | No | If enabled in YAML |
| `PLOT_ONLY` | Reuse sums | No | Yes | If enabled in YAML |
| `SUM_AND_PLOT` | Yes | Yes | Yes | If enabled in YAML |

The launcher does not currently expose `--write-csv`, `--write-xml` or an XML-only reuse mode;
use the corresponding direct command within a batch job/allocation, or adapt
its command list. `CONFIG` is assigned inside the launcher, so edit that
assignment to choose another YAML file. Logs go to `logs/GTMplots_v13_<jobid>.out`
and `.err`, including timing and maximum resident memory. Full curve plotting
can take tens of hours for ~22K POIs; adjust the default three-hour wall time
before requesting all curves.

## Generated outputs

All paths below are relative to `output.directory`. Matching output files are
overwritten; unrelated or obsolete files are not automatically removed.

### Summed hazard curves

`summed_curves/<model>_summed_hazard_curves.nc`: one NetCDF per model, with:

- `poi`, original `mih_thresholds` (metres), and `n_subductions_used` per POI.
- Summed annual exceedance-rate arrays for the selected families and enabled
  branches: six variables per family per branch (six for rate-only GL runs,
  or 24 for both families with GL plus non-GL).
- Model, source-directory and subduction-list metadata.

Rates are added across zones separately for each statistic at each threshold.
`NaN` contributions are treated as zero; valid zero curves remain zero.
POIs without finite mean-rate data in any zone are excluded. The count of
contributing zones is based on finite mean-rate data in the first enabled branch
(non-GL if both are enabled).
Percentile and CI columns are summed assuming **comonotonic source-zone
uncertainty**, not independently sampled uncertainty. These files contain annual
rates on the original MIH grid, not the inverted values used by XML.

### XML exports (generated with summation or `--write-xml`, GL only)

```text
<directory>/GTHM26-constant_mu-mean.xml
<directory>/GTHM26-variable_mu-mean.xml
```

With more than one model in `models:`, the file names are prefixed by `<model>_`
to avoid overwriting.

Each selected family has six files: `mean`, `median`, `p16`, `p84`, `CI25`
(lower CI) and `CI975` (upper CI), giving **12 files per model** when both families
are selected. The structure follows the INGV/TSUMAPS reference:

- `file_version` timestamp and `timeterm` from the configured exposure.
- `tsunamiName="GTHM26"`.
- `hazardModel Model="ALL"` text is currently fixed by family to
  `Davies_HS_constant_mu` or `Davies_HS_variable_mu`, even if the model directory
  label is `PTHA` or another name.
- One `HCNode` per matched POI, with `site/code` = POI identifier and
  `gmlpos` = `"latitude longitude"`.
- `<IML IMT="POE">` contains exactly these 15 targets:

```text
1.0 0.5 0.2 0.1 0.05 0.02 0.01 0.005 0.002 0.001 0.0005 0.0002 0.0001 0.00005 0.00002
```

`hazardCurve/MIH` contains the 15 corresponding heights in metres, computed by
inverting the summed annual-rate curve using log-log interpolation and target
rate `-log(1 - PoE) / exposure_years`. There is no extrapolation: unresolved
heights, including PoE = 1.0 and all-zero curves, are written as `None`.
These XML targets are fixed in the script, independently of the CSV PoE setting.

### NEAM CSV tables (only with --write-csv, GL only)

`epos_format_output/<model>_<family>_gl_epos_format.csv`: one file per selected
model/family, with `POI`, `Region`, `Lon`, `Lat`, `Depth`, `hc_link` and MIH-at-PoE
columns for six statistics (`avg`, `P02.5`, `P16`, `P50`, `P84`, `P97.5`).
PoEs come from `hazard.poe_probabilities_50yr` and exposure is **always 50 years**,
regardless of `hazard.exposure_period_years`. Region is `TBD`; depth comes from
the fourth coordinate column or is `NaN` when absent. Unresolved heights are
`NaN`. Export can be slow (~15 minutes per family in previous full-size runs).

### Optional curves and maps

Paths below are relative to `<output.directory>/<folder>/`, where `<folder>` is
the folder part of `output.prefix` (empty by default, i.e. `output.directory`
itself). If `output.prefix` is `folder/name` (or just `name`), every file name
below also starts with `name_`, e.g. `americas/americas_PTHA_PoE_50yr_1m.png`.
This lets you make several plot sets from the same `summed_curves/` without
overwriting each other; `summed_curves/` and the XML files are never prefixed.

- `curves/{gl,non_gl}/<family>/<model>/*.png`: one hazard-curve plot per POI with
  enough plottable values, showing PoE versus MIH and a return-period axis.
- `diagnostics/curve_diagnostics.csv`: plotting status and valid-value counts,
  written when the curve stage runs.
- `maps/{gl,non_gl}/<family>/<model>/*.png`: mean PoE maps at selected MIH
  thresholds and MIH maps at selected return periods for mean/median/p16/p84.
- `maps/comparison/{gl,non_gl}/<family>/`: fixed three-model panels with common
  scales and, when enabled, pairwise difference maps under `differences/`.

Preparing the input: csv_to_netcdf.py
-------------------------------------
GTMplots_v13.py reads NetCDF files, not the raw per-POI CSVs. csv_to_netcdf.py packs
the CSVs of each subduction (all_hc_<subduction>_<POI>.csv) into two files:

    hazard_curves_<subduction>_nogl.nc   columns without the _gl suffix
    hazard_curves_<subduction>_gl.nc     columns with the _gl suffix

Each file has dimensions (station, mih_thresholds). Stations are all POIs of the POI
file in a fixed order; DART stations (POI id starting with "DART") hold their non-GL
values in the _gl file. Column names are read from the CSV header.

POIs without matching CSVs remain in both NetCDF files with all-NaN hazard
values. Unreadable files or files with inconsistent MIH grids are skipped with
warnings and also leave NaN rows. Missing/skipped POIs are recorded in the global
attribute `pois_without_data`. Valid all-zero CSV curves are stored as zeros and
are not added to that attribute. Successful reads containing NaNs are not
automatically added to it either.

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