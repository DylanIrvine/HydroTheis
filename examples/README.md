# Example inputs

- `bores_decimal_degrees.csv`: four bores in longitude and latitude. Choose *Decimal degrees*.
- `schedule_step_changes.csv`: a step-change schedule for those bores (start times in years, rates in L/s).
- `bores_with_annual_volumes_MGA53.csv`: twelve bores in GDA2020 / MGA zone 53 (EPSG:7853), with
  `Year_1_ML_per_year` ... `Year_30_ML_per_year` columns. Choose *Projected coordinates*, MGA GDA2020, zone 53,
  set the rate unit to ML per yr, then upload the file as the bores: the schedule loads from the same file
  (year N starts at N - 1 years). This is the layout of the bore-by-bore pumping table used by the earlier
  Theis scripts.

The values are made up.
