# Jupyter notebooks for flattening MC orography experiments and adding CCKW perturbations
Jupyter notebooks for masking and Laplacian-filling model-level variables on JASMIN.

## What it does
Takes 3D model-level fields, applies a land/sea mask, and fills missing values
using an iterative Laplacian fill (137 levels, tol 1e-3).
Grib reformats rewrites the modified startdump files into grib format for use with RAL3 MetUM configs

## Files
- `data_tools.py` file of worker functions useful for these experiments and beyond
- `beta_infill.ipynb` notebook with flattened orography notes
- `grib_reformat_flat_orog.ipynb` script to convert modified startdumps with flat orog to grib
- `grib_reformat_CCKW.ipynb` same as above but for startdumps with CCKW perturbations and flattened orog

## Requirements
- Python 3.6, xarray, numpy
- Runs on the JASMIN Notebook Service (see environment.yml)

## Usage
1. Clone the repo on JASMIN
2. Open `notebooks/beta_infill.ipynb`
3. Adjust the mask and level range at the top of the notebook

## Author
Natasha Senior