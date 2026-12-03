# HydroTHEIS

Drawdown from pumping bores with the Theis (1935) solution, with uncertainty in T and S.

Current version: 0.1.0

A Streamlit app for the drawdown caused by one or more pumping bores, each with its own pumping
schedule. Transmissivity and storativity can be given as ranges; the app draws many pairs of values
and reports drawdown at chosen percentiles as time series at points, cross sections and maps.
Straight no-flow or constant-head boundaries can be added. It is part of the same suite as HydroSILO,
HydroPOINT, HydroSTITCH, HydroCAPTURE and the Hydrochem Workbench.

## Using it

The set-up is in the sidebar; the pumping rates and the outputs are in the main window. Everything updates
as you change it (results are cached, so changing a map colour does not recalculate anything).

Sidebar:

1. **Coordinates.** Decimal degrees (calculated in the UTM zone at the centre of the bores), projected
   eastings and northings in metres (UTM, MGA GDA2020 or GDA94, NAD83 UTM, ETRS89 UTM, British National
   Grid, NZTM, or any EPSG code in metres), or local x and y (no map background).
2. **Pumping bore locations.** Type them in, or upload a CSV or Excel file with a name and two coordinate
   columns. A file with `Year_1 ... Year_N` columns (one row per bore) also loads the pumping schedule.
   Bore radius sets the closest distance used.
3. **Pumping.** Rate units are a volume (L, kL, m³, ML, GL, US gal, ft³, acre-ft) per a time (s, min,
   h, d, yr). Step changes (with the unit of the start times) or a repeating season (months and years).
4. **Aquifer and uncertainty.** The percentiles; T directly or as K × b; S directly or as Ss × b. Each
   can be fixed, a median with low and high values at the percentiles, or a median with a factor. The
   distributions are not cut off at the low and high values. Number of samples, seed, and an optional
   correlation between ln T and ln S.
5. **Unconfined aquifer.** Optional Jacob (1944) correction.
6. **Boundaries.** Up to two straight lines, no-flow or constant-head.

Main window:

- **Pumping schedule.** The step-change table (typed or uploaded) or the seasonal rate for each bore.
- **Figure options.** Drawdown unit, the middle line and map (input T and S or the 50th percentile), panel
  letters and their position, download resolution.
- **Time series** at up to three points on one plot, with the total pumping above.
- **Cross section** at up to six times.
- **Maps** at a chosen time: by default the middle map large with the low and high percentile maps
  smaller beside it, a locator map of the country (or state) and the colour bar; or three equal maps side
  by side or stacked. Satellite imagery or plain, colours, contour levels, towns and up to three polygon
  or line files.
- **Downloads.** Each figure as a PNG; a workbook; a GeoTIFF of each map; or everything as a zip.

## Method notes

- **Units.** Calculations are in metres and days. A year is 365.25 days (the earlier scripts used 365).
- **Superposition.** Each change in rate is a new bore switched on at that time with the change in
  rate, and the effects of every bore are added. This is exact for step changes.
- **Well function.** W(u) = E1(u) from a table of ln W against ln u built from `scipy.special.exp1`,
  within 5e-6 of exp1 for u up to 60 (W is 0 above that).
- **Time series** are calculated directly at each point (241 times). **Maps and cross sections** use
  radial profiles: for each source, drawdown is calculated at 800 log-spaced distances (from the bore
  radius to the furthest cell) and interpolated onto the cells. This agrees with the direct calculation
  to about 0.1% of the largest drawdown (tested), and is much faster for many cells, bores and samples.
- **Uncertainty.** Split log-normal for each parameter: log-normal either side of the median, with the
  spread on each side set so that the low and high values fall exactly at the chosen percentiles. Latin
  hypercube samples (McKay et al. 1979); a correlation is applied to the normal scores. Percentiles are
  taken separately at each point, time and cell.
- **Percentile maps are not single-parameter maps.** Higher T gives less drawdown near a bore and more
  further away, so no single (T, S) pair bounds drawdown everywhere. Each cell of the high map is the
  drawdown that the chosen share of samples falls below at that cell.
- **Boundaries** by image bores (Ferris et al. 1962): same sign for no-flow, opposite for constant head.
  Two lines must be parallel (images cut off where their effect is below W(25), about 5e-13) or form a
  wedge of 180/n degrees around the bores. Mixed types that images cannot represent are refused. Cells
  beyond a boundary are blank.
- **Jacob correction.** s' = b(1 - sqrt(1 - 2s/b)), from s = s' - s'²/(2b). Where s >= b/2 the cell is
  dewatered: drawdown is set to b and the app says so.
- **Map extent (automatic).** The bores plus a margin of 1.5 times the radius of influence
  sqrt(2.25 T t / S) for the input values, or 1.25 times that for the high percentile of T/S when there
  is uncertainty, so the high map is not cut off.
- **Limits.** Up to 160,000 cells, and samples × cells up to 25 million for the maps.

## Checks

`tests/test_hydrotheis.py` checks the well function against exp1, the Theis solution and recovery
against closed forms, the radial-profile maps against the direct calculation, the same result as the
multistage calculation in the earlier `Theis_2d_v1.2.py` script, that injection and pumping cancel
where they should, boundaries (twice the drawdown on a no-flow line, zero on a constant-head line, the
number of images for 90 and 60 degree wedges, parallel lines, refused angles and mixed types), the Jacob
correction, the sampled percentiles and correlation, schedules (steps, seasons across the new year,
Year_N columns), coordinates and the GeoTIFF orientation. `tests/test_app_smoke.py` runs the app in each
coordinate mode.

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository layout

```
HydroTheis/
  app.py                    Streamlit front end
  hydrotheis/
    theis.py                well function, Theis with rate changes, Jacob correction
    engine.py               superposition over bores, images and samples; points, cross sections, maps
    uncertainty.py          split log-normal distributions and Latin hypercube samples
    boundaries.py           straight boundaries and image bores
    schedule.py             step and seasonal schedules
    coords.py               coordinate systems
    inputs.py               reading uploaded bores and schedules
    plots.py                plan, schedule, samples, time series and cross section figures
    maps.py                 drawdown maps (imagery, towns and layers taken from the Hydrochem Workbench)
    outputs.py              workbook, GeoTIFFs, grid table
    run_counter.py          shared run total (Upstash Redis over REST)
    data/                   Natural Earth outlines for plain maps
  examples/                 example bore and schedule files
  tests/
  logo/
  PrevCode/                 the earlier scripts
```

## Privacy and the run counter

Inputs and uploads are held in memory for the session only. With satellite imagery, the map extent is
sent to Esri to fetch tiles. The only thing recorded is a running total of completed runs, kept in an
Upstash Redis database under the key `hydrotheis_run_count` if `[upstash] url` and `token` are in the
Streamlit secrets. `.streamlit/secrets.toml` is in `.gitignore`.

## How to cite

Irvine, D.J. (2026). HydroTHEIS (version 0.1.0) [Web application]. Charles Darwin University.

## References

Ferris, J.G., Knowles, D.B., Brown, R.H., and Stallman, R.W. (1962). Theory of aquifer tests. U.S.
Geological Survey Water-Supply Paper 1536-E.

Jacob, C.E. (1944). Notes on determining permeability by pumping tests under water-table conditions.
U.S. Geological Survey open-file report.

Kruseman, G.P., and de Ridder, N.A. (1994). Analysis and evaluation of pumping test data (2nd edition).
ILRI Publication 47, Wageningen.

McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A comparison of three methods for selecting values
of input variables in the analysis of output from a computer code. Technometrics 21(2), 239-245.

Theis, C.V. (1935). The relation between the lowering of the piezometric surface and the rate and
duration of discharge of a well using ground-water storage. Eos, Transactions American Geophysical Union
16(2), 519-524.

## Licence

Copyright (c) 2026 Charles Darwin University. All rights reserved. See `LICENSE`.
