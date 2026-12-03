# -*- coding: utf-8 -*-
"""
Created on Fri Apr  3 08:44:17 2026
FIrst attempt to translate from a simplified 1D model (albeit with temporally
varying extractions), to a 2D implementation of the Theis solution.


@author: dirvine
"""

from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.special import exp1
from pyproj import Transformer
import rasterio
from rasterio.transform import from_origin

#%% ========================= User inputs

input_file = r"C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\Bore_By_Bore_Pumping_DI.xlsx"
sheet_name = 'BoreDetailed'

output_folder = Path(r"C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\S=0p04")
output_folder.mkdir(parents=True, exist_ok=True)

# Aquifer properties
K = 190.0          # m/day
Ss = 0.04         # 1/m
b = 1.0            # m

# Time handling
days_per_year = 365.0
output_times_years = [1, 5, 10, 20, 30]

# Grid settings
padding_m = 25000.0
cell_size_m = 500.0

# Bore/well-cell handling
min_effective_radius_m = None   # if None, will use 0.5 * cell_size_m

# Plot settings
make_maps = True
make_slices = True
contour_levels = 10

# Column names expected in the input spreadsheet
easting_col = "Easting"
northing_col = "Northing"


#%% plot settings
plt.style.use("default")
plt.rc("axes", linewidth=0.5)
plt.rcParams.update({"font.size": 8, "legend.labelspacing": 0.1})
plt.matplotlib.rc("font", **{"sans-serif": "Arial", "family": "sans-serif"})
plt.rcParams["lines.linewidth"] = 1
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"

#%% ========================= Helper functions

def load_bore_table(file_path, sheet_name=0):
    file_path = Path(file_path)
    suffix = file_path.suffix.lower()

    if suffix in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
    elif suffix == ".csv":
        df = pd.read_csv(file_path)
    else:
        raise ValueError("Input file must be .xlsx, .xls, or .csv")

    df.columns = [str(c).strip() for c in df.columns]
    return df


def find_year_columns(columns):
    """
    Accepts names like:
    Year_1_ML_per_year, Year_2_ML_per_year, ..., Year_30_ML_per_year
    """
    year_map = {}
    pattern = re.compile(r"^Year_(\d+)_ML_per_year$", re.IGNORECASE)

    for col in columns:
        match = pattern.match(str(col).strip())
        if match:
            year_num = int(match.group(1))
            year_map[year_num] = col

    if not year_map:
        raise ValueError("No pumping columns found matching pattern like 'Year_1_ML_per_year'.")

    years = sorted(year_map.keys())

    if years[0] != 1:
        raise ValueError("Pumping years must start at Year_1_ML_per_year.")

    return year_map, years


def build_common_schedule_from_years(year_numbers, days_per_year=365.0, q_unit="ML/y"):
    """
    Creates common stage start times from a year-based schedule.

    Interpretation:
    Year 1 pumping applies over [0, 365)
    Year 2 pumping applies over [365, 730)
    etc.

    Returns:
        t_changes_days : stage start times in days
        tf_days        : end of simulation in days
    """
    n_years = max(year_numbers)
    t_changes_days = np.arange(0, n_years, dtype=float) * days_per_year
    tf_days = n_years * days_per_year
    return t_changes_days, tf_days


def ml_per_year_to_m3_per_day(q_ml_per_year, days_per_year=365.0):
    q = np.asarray(q_ml_per_year, dtype=float)
    return q * 1000.0 / days_per_year


def compute_dq(q_m3_per_day):
    q = np.asarray(q_m3_per_day, dtype=float)
    dq = np.empty_like(q)
    dq[0] = q[0]
    dq[1:] = q[1:] - q[:-1]
    return dq


def theis_drawdown(q_m3_per_day, K, b, r, Ss, t_days):
    """
    Vectorized Theis drawdown for either:
    - scalar time with array r
    - array time with scalar r
    - array time with array r only if broadcastable

    Returns shape from broadcasting r and t_days.
    """
    T = K * b
    S = Ss * b

    r = np.asarray(r, dtype=float)
    t = np.asarray(t_days, dtype=float)

    r_b, t_b = np.broadcast_arrays(r, t)
    s = np.zeros_like(r_b, dtype=float)

    mask = t_b > 0.0
    if np.any(mask):
        u = (S * r_b[mask] * r_b[mask]) / (4.0 * T * t_b[mask])
        s[mask] = (q_m3_per_day / (4.0 * np.pi * T)) * exp1(u)

    return s


def multistage_theis_single_time_grid(t_out_days, t_changes, dq, K, b, r_grid, Ss):
    """
    Drawdown field from one bore at one output time.
    """
    total = np.zeros_like(r_grid, dtype=float)

    for ti, dqi in zip(t_changes, dq):
        tau = t_out_days - ti
        if tau > 0.0:
            total += theis_drawdown(dqi, K, b, r_grid, Ss, tau)

    return total


def build_regular_grid(xmin, xmax, ymin, ymax, cell_size):
    """
    Returns cell-centre coordinates and 2D meshgrids.
    """
    x_centres = np.arange(xmin + cell_size / 2.0, xmax, cell_size)
    y_centres = np.arange(ymin + cell_size / 2.0, ymax, cell_size)

    xx, yy = np.meshgrid(x_centres, y_centres)
    return x_centres, y_centres, xx, yy


def distance_grid(xx, yy, x0, y0, min_radius):
    r = np.sqrt((xx - x0) ** 2 + (yy - y0) ** 2)
    r[r < min_radius] = min_radius
    return r


def save_grid_csv(grid, x_centres, y_centres, out_csv):
    df = pd.DataFrame(grid, index=y_centres, columns=x_centres)
    df.index.name = "Northing"
    df.columns.name = "Easting"
    df.to_csv(out_csv)


def plot_grid(grid, x_centres, y_centres, bores_df, time_years, out_png):
    fig = plt.figure(figsize=(8, 6))
    ax = plt.axes([0.11, 0.11, 0.78, 0.80])

    im = ax.imshow(
        grid,
        origin="lower",
        extent=[x_centres[0], x_centres[-1], y_centres[0], y_centres[-1]],
        aspect="equal"
    )

    bore_x = bores_df[easting_col].values
    bore_y = bores_df[northing_col].values
    ax.scatter(bore_x, bore_y, s=8, edgecolors="k", linewidths=0.3)

    try:
        cs = ax.contour(
            x_centres,
            y_centres,
            grid,
            levels=contour_levels,
            linewidths=0.6
        )
        ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")
    except Exception:
        pass

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Drawdown (m)")

    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_title(f"Theis drawdown at t = {time_years:g} years")

    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def extract_central_slices(grid, x_centres, y_centres):
    """
    Extract row/column slices through the grid centre.
    """
    row_idx = len(y_centres) // 2
    col_idx = len(x_centres) // 2

    x_slice = pd.DataFrame({
        "Easting": x_centres,
        "Drawdown_m": grid[row_idx, :]
    })

    y_slice = pd.DataFrame({
        "Northing": y_centres,
        "Drawdown_m": grid[:, col_idx]
    })

    return x_slice, y_slice, row_idx, col_idx


def plot_slices(results, metadata, output_times_years, out_png):
    x_centres = metadata["x_centres"]
    y_centres = metadata["y_centres"]

    row_idx = len(y_centres) // 2

    fig = plt.figure(figsize=(17.5/2.54, 9/2.54))
    ax = plt.axes([0.08, 0.12, 0.86, 0.78])

    for t_years in output_times_years:
        if t_years not in results:
            continue

        grid = results[t_years]
        ax.plot(
            x_centres,
            grid[row_idx, :],
            label=f"{t_years:g} years"
        )

    ax.set_xlim(x_centres.min(), x_centres.max() )
    ax.set_ylim(0)
    ax.invert_yaxis()
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Drawdown (m)")
    ax.set_title("Central Easting slices")
    ax.legend(frameon=False)

    plt.savefig(out_png, dpi=600)
    plt.close(fig)

def save_x_slice_csv(
    results,
    metadata,
    output_times_years,
    out_csv,
    target_northing=None,
    utm_epsg=32753,
    geographic_epsg=4326
):
    """
    Save an east-west slice of drawdown to CSV.

    Output columns:
        Easting
        Northing
        Longitude
        Latitude
        Drawdown_t_<time>_years_m   for each requested output time

    Parameters
    ----------
    results : dict
        Dictionary of model grids keyed by time in years.
    metadata : dict
        Must contain at least:
            - "x_centres"
            - "y_centres"
    output_times_years : list
        Times to export, e.g. [1, 5, 10, 20, 30]
    out_csv : str or Path
        Output CSV filename.
    target_northing : float or None, optional
        If None, uses the middle row of the model grid.
        If given, uses the row whose northing is closest to this value.
    utm_epsg : int, optional
        Source projected CRS of x/y coordinates.
    geographic_epsg : int, optional
        Output geographic CRS for lon/lat.
    """
    x_centres = np.asarray(metadata["x_centres"], dtype=float)
    y_centres = np.asarray(metadata["y_centres"], dtype=float)

    if target_northing is None:
        row_idx = len(y_centres) // 2
    else:
        row_idx = np.argmin(np.abs(y_centres - float(target_northing)))

    y_fixed = float(y_centres[row_idx])

    transformer = Transformer.from_crs(
        utm_epsg, geographic_epsg, always_xy=True
    )
    lons, lats = transformer.transform(
        x_centres,
        np.full_like(x_centres, y_fixed, dtype=float)
    )

    df_out = pd.DataFrame({
        "Easting": x_centres,
        "Northing": np.full_like(x_centres, y_fixed, dtype=float),
        "Longitude": lons,
        "Latitude": lats
    })

    for t_years in output_times_years:
        if t_years not in results:
            continue

        grid = np.asarray(results[t_years], dtype=float)
        df_out[f"Drawdown_t_{t_years:g}_years_m"] = grid[row_idx, :]

    df_out.to_csv(out_csv, index=False)
    return df_out  
    
def plot_slices_lon(results, metadata, output_times_years, out_png):
    x_centres = metadata["x_centres"]
    y_centres = metadata["y_centres"]

    row_idx = len(y_centres) // 2
    y_fixed = y_centres[row_idx]

    transformer = Transformer.from_crs(32753, 4326, always_xy=True)
    lons, lats = transformer.transform(x_centres, np.full_like(x_centres, y_fixed))

    fig = plt.figure(figsize=(17.5/2.54, 9/2.54))
    ax = plt.axes([0.08, 0.12, 0.86, 0.78])

    for t_years in output_times_years:
        if t_years not in results:
            continue

        grid = results[t_years]
        ax.plot(
            lons,
            grid[row_idx, :],
            label=f"{t_years:g} years"
        )

    ax.set_xlim(lons.min(), lons.max())
    ax.set_ylim(0)
    ax.invert_yaxis()
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Drawdown (m)")
    #ax.set_title("Central Easting slices")
    ax.legend(frameon=False)

    plt.savefig(out_png, dpi=600)
    plt.close(fig)    

def build_bore_schedules(df, year_map, days_per_year):
    """
    Returns a list of bore dictionaries containing x, y, q, dq.
    """
    bores = []

    for i, row in df.iterrows():
        q_ml_y = [row[year_map[y]] for y in sorted(year_map.keys())]
        q_m3_d = ml_per_year_to_m3_per_day(q_ml_y, days_per_year=days_per_year)
        dq = compute_dq(q_m3_d)

        bores.append({
            "row_index": i,
            "x": float(row[easting_col]),
            "y": float(row[northing_col]),
            "q_m3_per_day": q_m3_d,
            "dq": dq
        })

    return bores


def run_theis_2d_model(
    bore_df,
    K,
    Ss,
    b,
    output_times_years,
    padding_m,
    cell_size_m,
    days_per_year
):
    year_map, year_numbers = find_year_columns(bore_df.columns)
    t_changes, tf_days = build_common_schedule_from_years(
        year_numbers,
        days_per_year=days_per_year
    )

    output_times_days = np.asarray(output_times_years, dtype=float) * days_per_year

    xmin = bore_df[easting_col].min() - padding_m
    xmax = bore_df[easting_col].max() + padding_m
    ymin = bore_df[northing_col].min() - padding_m
    ymax = bore_df[northing_col].max() + padding_m

    x_centres, y_centres, xx, yy = build_regular_grid(
        xmin, xmax, ymin, ymax, cell_size_m
    )

    effective_radius = min_effective_radius_m
    if effective_radius is None:
        effective_radius = 0.5 * cell_size_m

    bores = build_bore_schedules(bore_df, year_map, days_per_year)

    results = {}
    for t_years, t_days in zip(output_times_years, output_times_days):
        total_grid = np.zeros_like(xx, dtype=float)

        for bore in bores:
            r_grid = distance_grid(xx, yy, bore["x"], bore["y"], effective_radius)
            s_grid = multistage_theis_single_time_grid(
                t_out_days=t_days,
                t_changes=t_changes,
                dq=bore["dq"],
                K=K,
                b=b,
                r_grid=r_grid,
                Ss=Ss
            )
            total_grid += s_grid

        results[t_years] = total_grid

    metadata = {
        "x_centres": x_centres,
        "y_centres": y_centres,
        "xx": xx,
        "yy": yy,
        "xmin": xmin,
        "xmax": xmax,
        "ymin": ymin,
        "ymax": ymax,
        "t_changes_days": t_changes,
        "tf_days": tf_days,
        "output_times_days": output_times_days,
        "output_times_years": output_times_years,
        "cell_size_m": cell_size_m,
        "effective_radius_m": effective_radius
    }

    return results, metadata


def write_outputs(results, metadata, bore_df, output_folder):
    x_centres = metadata["x_centres"]
    y_centres = metadata["y_centres"]

    summary_rows = []

    for t_years, grid in results.items():
        time_tag = f"{t_years:g}".replace(".", "p")

        out_csv = output_folder / f"drawdown_grid_t_{time_tag}_years.csv"
        save_grid_csv(grid, x_centres, y_centres, out_csv)

        if make_maps:
            out_png = output_folder / f"drawdown_map_t_{time_tag}_years.png"
            plot_grid(grid, x_centres, y_centres, bore_df, t_years, out_png)

        if make_slices:
            out_slice_png = output_folder / "slices_all_times.png"
            plot_slices_lon(results, metadata, output_times_years, out_slice_png)

        summary_rows.append({
            "Time_years": t_years,
            "Min_drawdown_m": np.nanmin(grid),
            "Max_drawdown_m": np.nanmax(grid),
            "Mean_drawdown_m": np.nanmean(grid)
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(output_folder / "drawdown_summary.csv", index=False)

    grid_meta = pd.DataFrame([{
        "xmin": metadata["xmin"],
        "xmax": metadata["xmax"],
        "ymin": metadata["ymin"],
        "ymax": metadata["ymax"],
        "cell_size_m": metadata["cell_size_m"],
        "ncols": len(metadata["x_centres"]),
        "nrows": len(metadata["y_centres"]),
        "effective_radius_m": metadata["effective_radius_m"]
    }])
    grid_meta.to_csv(output_folder / "grid_metadata.csv", index=False)

def plot_result_contours_latlon(results, metadata, selected_year, bore_df=None,
                                utm_epsg=32753, geographic_epsg=4326,
                                n_contours=15, output_png=None, cmap='viridis'):
    if selected_year not in results:
        raise ValueError(f"Selected year {selected_year} not found in results.")

    grid = results[selected_year]
    xx = metadata["xx"]
    yy = metadata["yy"]

    transformer = Transformer.from_crs(utm_epsg, geographic_epsg, always_xy=True)

    lon, lat = transformer.transform(xx, yy)

    fig = plt.figure(figsize=(12/2.54, 10/2.54))
    ax = plt.axes([0.13, 0.12, 0.84, 0.78])

    cf = ax.contourf(lon, lat, grid, levels=n_contours, cmap=cmap)
    cs = ax.contour(lon, lat, grid, levels=n_contours, linewidths=0.6)
    ax.clabel(cs, inline=True, fontsize=6, fmt="%.2f")

    cbar = plt.colorbar(cf, ax=ax)
    cbar.set_label("Drawdown (m)")

    if bore_df is not None:
        bx = bore_df[easting_col].to_numpy(dtype=float)
        by = bore_df[northing_col].to_numpy(dtype=float)
        bore_lon, bore_lat = transformer.transform(bx, by)

        ax.scatter(
            bore_lon,
            bore_lat,
            s=10,
            c="k",
            edgecolors="white",
            linewidths=0.3,
            label="Bores"
        )
        ax.legend(loc="best", frameon=False)

    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_title(f"Theis drawdown contour plot at t = {selected_year:g} years")

    if output_png is not None:
        plt.savefig(output_png, dpi=300)

    plt.savefig('test.png', dpi=600)
    plt.close()

def export_results_to_geotiff(
    results,
    metadata,
    output_folder,
    utm_epsg=32753,
    nodata_value=np.nan,
    dtype="float32"
):
    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)

    x_centres = metadata["x_centres"]
    y_centres = metadata["y_centres"]
    cell_size = metadata["cell_size_m"]

    xmin = x_centres.min() - cell_size / 2.0
    ymax = y_centres.max() + cell_size / 2.0

    transform = from_origin(xmin, ymax, cell_size, cell_size)

    for t_years, grid in results.items():
        out_tif = output_folder / f"drawdown_t_{str(t_years).replace('.', 'p')}_years.tif"

        # rasterio expects row 0 at top, so flip vertically
        grid_to_write = np.flipud(grid).astype(dtype)

        with rasterio.open(
            out_tif,
            "w",
            driver="GTiff",
            height=grid.shape[0],
            width=grid.shape[1],
            count=1,
            dtype=dtype,
            crs=f"EPSG:{utm_epsg}",
            transform=transform,
            nodata=nodata_value
        ) as dst:
            dst.write(grid_to_write, 1)
            
def bilinear_interpolate_from_grid(x, y, grid, metadata):
    x_centres = metadata["x_centres"]
    y_centres = metadata["y_centres"]
    cell_size = metadata["cell_size_m"]

    xmin_c = x_centres[0]
    ymin_c = y_centres[0]

    col = (x - xmin_c) / cell_size
    row = (y - ymin_c) / cell_size

    j0 = int(np.floor(col))
    i0 = int(np.floor(row))
    j1 = j0 + 1
    i1 = i0 + 1

    if i0 < 0 or j0 < 0 or i1 >= grid.shape[0] or j1 >= grid.shape[1]:
        return np.nan

    dx = col - j0
    dy = row - i0

    v00 = grid[i0, j0]
    v01 = grid[i0, j1]
    v10 = grid[i1, j0]
    v11 = grid[i1, j1]

    v0 = v00 * (1 - dx) + v01 * dx
    v1 = v10 * (1 - dx) + v11 * dx
    v = v0 * (1 - dy) + v1 * dy

    return v            

def extract_transect_drawdown(
    results,
    metadata,
    start_lat,
    start_lon,
    end_lat,
    end_lon,
    n_points=200,
    utm_epsg=32753,
    geographic_epsg=4326
):
    transformer_to_utm = Transformer.from_crs(geographic_epsg, utm_epsg, always_xy=True)

    x0, y0 = transformer_to_utm.transform(start_lon, start_lat)
    x1, y1 = transformer_to_utm.transform(end_lon, end_lat)

    xs = np.linspace(x0, x1, n_points)
    ys = np.linspace(y0, y1, n_points)

    distance_m = np.sqrt((xs - x0) ** 2 + (ys - y0) ** 2)
    distance_km = distance_m / 1000.0

    out = pd.DataFrame({
        "Easting": xs,
        "Northing": ys,
        "Distance_km": distance_km
    })

    for t_years, grid in results.items():
        vals = [bilinear_interpolate_from_grid(x, y, grid, metadata) for x, y in zip(xs, ys)]
        out[f"Drawdown_t_{t_years}_years_m"] = vals

    return out

def plot_transect_drawdown(
    transect_df,
    output_png=None
):
    fig = plt.figure(figsize=(12/2.54, 10/2.54))
    ax = plt.axes([0.12, 0.12, 0.80, 0.78])

    drawdown_cols = [c for c in transect_df.columns if c.startswith("Drawdown_t_")]

    for col in drawdown_cols:
        label = col.replace("Drawdown_t_", "").replace("_years_m", " years")
        ax.plot(transect_df["Distance_km"], transect_df[col], label=label)

    ax.invert_yaxis()
    ax.set_xlabel("Distance along transect (km)")
    ax.set_ylabel("Drawdown (m)")
    ax.set_title("Drawdown along transect")
    ax.legend(frameon=False)

    if output_png is not None:
        plt.savefig(output_png, dpi=300)

    plt.show()

def extract_drawdown_timeseries_at_latlon(
    results,
    metadata,
    lat,
    lon,
    utm_epsg=32753,
    geographic_epsg=4326
):
    transformer_to_utm = Transformer.from_crs(geographic_epsg, utm_epsg, always_xy=True)
    x, y = transformer_to_utm.transform(lon, lat)

    rows = []
    for t_years, grid in results.items():
        dd = bilinear_interpolate_from_grid(x, y, grid, metadata)
        rows.append({
            "Time_years": t_years,
            "Drawdown_m": dd,
            "Easting": x,
            "Northing": y,
            "Longitude": lon,
            "Latitude": lat
        })

    ts_df = pd.DataFrame(rows).sort_values("Time_years").reset_index(drop=True)
    return ts_df

def plot_drawdown_timeseries(
    ts_df,
    output_png=None
):
    fig = plt.figure(figsize=(8, 5))
    ax = plt.axes([0.12, 0.12, 0.80, 0.78])

    ax.plot(ts_df["Time_years"], ts_df["Drawdown_m"], marker="o")
    ax.invert_yaxis()
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Drawdown (m)")
    ax.set_title("Drawdown time series at specified location")

    if output_png is not None:
        plt.savefig(output_png, dpi=300)

    plt.show()

#%% ========================= Run

bore_df = load_bore_table(input_file, sheet_name=sheet_name)

required_cols = [easting_col, northing_col]
missing = [c for c in required_cols if c not in bore_df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

results, metadata = run_theis_2d_model(
    bore_df=bore_df,
    K=K,
    Ss=Ss,
    b=b,
    output_times_years=output_times_years,
    padding_m=padding_m,
    cell_size_m=cell_size_m,
    days_per_year=days_per_year
)

write_outputs(results, metadata, bore_df, output_folder)

print("Done.")
print(f"Outputs written to: {output_folder}")

#%% basic plot to assess output


plot_result_contours_latlon(
    results=results,
    metadata=metadata,
    selected_year=30,
    bore_df=bore_df,
    cmap='Blues',
    output_png=output_folder / "drawdown_contour_latlon_t_10_years.png"
)

#%% export geotif

export_results_to_geotiff(
    results=results,
    metadata=metadata,
    output_folder=output_folder / "geotiffs"
)

#%% time series 
ts_df = extract_drawdown_timeseries_at_latlon(
    results=results,
    metadata=metadata,
    lat=-20.856,
    lon=134.25
)

ts_df.to_csv(output_folder / "drawdown_timeseries_point.csv", index=False)

plot_drawdown_timeseries(
    ts_df,
    output_png=output_folder / "drawdown_timeseries_point.png"
)

#%% Saving drawdown at a slice

slice_df = save_x_slice_csv(
    results=results,
    metadata=metadata,
    output_times_years=output_times_years,
    out_csv=output_folder / f"slice_x_all_times_S={Ss*b}.csv"
)