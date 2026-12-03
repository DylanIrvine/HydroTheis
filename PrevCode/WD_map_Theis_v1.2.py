# -*- coding: utf-8 -*-
"""
Created on Wed Oct 16 03:49:47 2024

@author: dirvine
"""
#%% libs
import os
import rasterio
import numpy as np 
import geopandas as gpd
import pandas as pd 
import contextily as ctx

from pyproj import Transformer
from rasterio.warp import reproject, Resampling
from rasterio.transform import array_bounds, from_bounds
from pyproj import Geod

import matplotlib as mpl 
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import matplotlib.patches as mpatches
from   matplotlib.ticker import FormatStrFormatter
#from   matplotlib.colors import Normalize
#from   matplotlib.colors import LinearSegmentedColormap
#from   matplotlib.cm import ScalarMappable

#from rasterio.plot import show
#from glob import glob
#from mpl_toolkits.axes_grid1 import make_axes_locatable
#from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

#%% USER INPUTS
# =============================================================================
# CRS to plot in (lon/lat). Basemap tiles are natively 3857 but contextily can
# handle 4326 if you tell it via crs="EPSG:4326".
PLOT_CRS = "EPSG:4326"   # <<< KEY

# Geographic plot window (degrees) for main map (lon/lat)
X_MIN, X_MAX = 133.0, 135.4
Y_MIN, Y_MAX = -22.2, -20.2

# Zoom panel window (degrees)
X_MIN_Z, X_MAX_Z = 134.01, 134.35
Y_MIN_Z, Y_MAX_Z = -20.92, -20.75
# [134.05, 134.15,134.15,134.05,134.05],[-20.92,-20.92,-21.03,-21.03,-20.92]


# DEM path
tif_path = r"C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\pGDE_Pike_32653.tif"

# Shapefiles & data
aus_shpfolder =  r'C:\Users\dirvine\OneDrive - Charles Darwin University\Research\202x_Clem_Yihan_Francesco\SpatialData\Aus_shp_files\STE_2021_AUST_SHP_GDA94'
aus_shp = 'STE_2021_AUST_GDA94.shp'

wd_shpfolder = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Data\ShapeFilesFromTobiah'
flood_shp = 'floodOuts.shp'
wdmz_shp = 'WD_WMZs.shp'

data_folder = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis'
fnamein = 'SingletonBorefield_digitized_w_lat_lon.csv'

drawdown_folder = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\S=0p04\geotiffs'
drawdown_tif = 'drawdown_t_30_years.tif'

# Output
out_folder = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis'
out_png = 'WD_map_Theis_v1.2_30_y_mid_S.png'

# Figure dims (cm)
figx = 17.5
figy =8

# DEM visual settings
DEM_VMAX = 700
DEM_ALPHA = 0.60         # <<< KEY (see-through so basemap is visible)
BASEMAP_MAIN_ZOOM = 9    # tweak as desired
BASEMAP_ZOOM_ZOOM = 13

#%% function for scale bar

GEOD = Geod(ellps="WGS84")

def add_km_scalebar(ax, km, loc="lower right", pad=0.1,
                    text_size=8, bar_thickness_frac=0.006, color="k"):
    """
    Add a horizontal scalebar of `km` kilometers to axes in EPSG:4326.

    Notes
    -----
    * `color` sets BOTH the bar and the label color (AnchoredSizeBar behavior).
    * If you need contrasting text vs bar, switch to a custom artist workflow.
    """
    # central point of the current view
    x0 = float(np.mean(ax.get_xlim()))
    y0 = float(np.mean(ax.get_ylim()))

    # move due east by km to get horizontal delta in degrees
    lon2, lat2, _ = GEOD.fwd(x0, y0, 90.0, km * 1000.0)
    bar_len_deg = lon2 - x0

    # bar thickness in data units (degrees latitude)
    y_span = abs(ax.get_ylim()[1] - ax.get_ylim()[0])
    size_vertical = y_span * bar_thickness_frac

    fontprops = fm.FontProperties(size=text_size)

    sb = AnchoredSizeBar(
        transform=ax.transData,
        size=bar_len_deg,             # length in degrees of longitude
        label=f"{int(km)} km",
        loc=loc,
        pad=pad,
        color=color,                  # applies to bar AND label
        frameon=False,
        size_vertical=size_vertical,
        sep=2,
        label_top=False,
        fontproperties=fontprops,
        zorder = 10000# <— set label size here
    )
    ax.add_artist(sb)
    return sb


#%% Load data
# =============================================================================
# Australia shapefile (GDA94 -> 4326)
os.chdir(aus_shpfolder)
aus = gpd.read_file(aus_shp)
aus = aus.to_crs(PLOT_CRS)   # <<< KEY

# Western Davs shapefiles
os.chdir(wd_shpfolder)
flood = gpd.read_file(flood_shp).to_crs(PLOT_CRS)   # <<< KEY
wdmz  = gpd.read_file(wdmz_shp).to_crs(PLOT_CRS)    # <<< KEY

# Groundwater data
os.chdir(data_folder)
df = pd.read_csv(fnamein)
df2 = pd.read_csv('SingletonAverageLocs.csv')


#%% pGDV: read and reproject to EPSG:4326 if necessary
# =============================================================================
with rasterio.open(tif_path) as src:
    dem_native = src.read(1).astype(float)
    dem_native = np.where(np.isfinite(dem_native), dem_native, np.nan)

    dem_src_crs = src.crs
    dem_src_transform = src.transform
    dem_src_bounds = src.bounds

    if dem_src_crs is None:
        dem_src_crs = rasterio.crs.CRS.from_epsg(32753)   # check this assumption

    if dem_src_crs.to_string() != PLOT_CRS:
        dem_dst_crs = rasterio.crs.CRS.from_string(PLOT_CRS)

        transformer = Transformer.from_crs(dem_src_crs, dem_dst_crs, always_xy=True)
        dem_llx, dem_lly = transformer.transform(dem_src_bounds.left,  dem_src_bounds.bottom)
        dem_urx, dem_ury = transformer.transform(dem_src_bounds.right, dem_src_bounds.top)

        xres = yres = 0.0005
        dem_width  = int(np.ceil((dem_urx - dem_llx) / xres))
        dem_height = int(np.ceil((dem_ury - dem_lly) / yres))

        dem_dst_transform = from_bounds(dem_llx, dem_lly, dem_urx, dem_ury, dem_width, dem_height)
        dem_4326 = np.full((dem_height, dem_width), np.nan, dtype=np.float32)

        reproject(
            source=dem_native,
            destination=dem_4326,
            src_transform=dem_src_transform,
            src_crs=dem_src_crs,
            dst_transform=dem_dst_transform,
            dst_crs=dem_dst_crs,
            resampling=Resampling.bilinear,
            dst_nodata=np.nan
        )

        dem_data = dem_4326
        dem_left, dem_bottom, dem_right, dem_top = array_bounds(
            dem_data.shape[0], dem_data.shape[1], dem_dst_transform
        )
    else:
        dem_data = dem_native
        dem_left   = dem_src_bounds.left
        dem_bottom = dem_src_bounds.bottom
        dem_right  = dem_src_bounds.right
        dem_top    = dem_src_bounds.top

print("pGDE CRS:", dem_src_crs)
print("pGDE bounds native:", dem_src_bounds)
print("pGDE bounds plot CRS:", dem_left, dem_bottom, dem_right, dem_top)


#%% prepare drawdown file
# =============================================================================
drawdown_levels = [4, 5, 10, 20, 30, 40, 50]

drawdown_tif_path = os.path.join(drawdown_folder, drawdown_tif)

with rasterio.open(drawdown_tif_path) as src:
    dd_native = src.read(1).astype(float)
    dd_native = np.where(np.isfinite(dd_native), dd_native, np.nan)

    dd_src_crs = src.crs
    dd_src_transform = src.transform
    dd_src_bounds = src.bounds

    if dd_src_crs is None:
        dd_src_crs = rasterio.crs.CRS.from_epsg(32753)   # check this assumption

    if dd_src_crs.to_string() != PLOT_CRS:
        dd_dst_crs = rasterio.crs.CRS.from_string(PLOT_CRS)

        transformer = Transformer.from_crs(dd_src_crs, dd_dst_crs, always_xy=True)
        dd_llx, dd_lly = transformer.transform(dd_src_bounds.left,  dd_src_bounds.bottom)
        dd_urx, dd_ury = transformer.transform(dd_src_bounds.right, dd_src_bounds.top)

        xres = yres = 0.0005
        dd_width  = int(np.ceil((dd_urx - dd_llx) / xres))
        dd_height = int(np.ceil((dd_ury - dd_lly) / yres))

        dd_dst_transform = from_bounds(dd_llx, dd_lly, dd_urx, dd_ury, dd_width, dd_height)
        dd_4326 = np.full((dd_height, dd_width), np.nan, dtype=np.float32)

        reproject(
            source=dd_native,
            destination=dd_4326,
            src_transform=dd_src_transform,
            src_crs=dd_src_crs,
            dst_transform=dd_dst_transform,
            dst_crs=dd_dst_crs,
            resampling=Resampling.bilinear,
            dst_nodata=np.nan
        )

        dd_data = dd_4326
        dd_left, dd_bottom, dd_right, dd_top = array_bounds(
            dd_data.shape[0], dd_data.shape[1], dd_dst_transform
        )

    else:
        dd_data = dd_native
        dd_left   = dd_src_bounds.left
        dd_bottom = dd_src_bounds.bottom
        dd_right  = dd_src_bounds.right
        dd_top    = dd_src_bounds.top

print("Drawdown CRS:", dd_src_crs)
print("Drawdown bounds native:", dd_src_bounds)
print("Drawdown bounds plot CRS:", dd_left, dd_bottom, dd_right, dd_top)


"""
# is this the issue, why the contours plot in the incorrect locations?
# Build coordinate arrays for contouring drawdown only
dd_x = np.linspace(dd_left, dd_right, dd_data.shape[1])
dd_y = np.linspace(dd_bottom, dd_top, dd_data.shape[0])
dd_xx, dd_yy = np.meshgrid(dd_x, dd_y)
"""
rows, cols = np.indices(dd_data.shape)

xs, ys = rasterio.transform.xy(dd_dst_transform, rows, cols, offset='center')

dd_xx = np.asarray(xs).reshape(dd_data.shape)
dd_yy = np.asarray(ys).reshape(dd_data.shape)


print("dd_data shape:", dd_data.shape)
print("dd_xx shape:", dd_xx.shape)
print("dd_yy shape:", dd_yy.shape)

#%% Plot settings

# =============================================================================


os.chdir(out_folder)
plt.style.use('default')
plt.rc("axes", linewidth=0.8)
plt.rcParams.update({'font.size': 8})
plt.rcParams.update({'legend.labelspacing': 0.1})
plt.matplotlib.rc('font', **{'sans-serif': 'Arial', 'family': 'sans-serif'})
plt.rcParams['lines.linewidth'] = 1
plt.rcParams['xtick.direction'] = 'inout'
plt.rcParams['ytick.direction'] = 'inout'

# Panel geometry
x0, y0, xw, yh = -0.05, 0.44, 0.48, 0.48

# =============================================================================
# Figure
# =============================================================================
fig = plt.figure(figsize=(figx/2.54, figy/2.54))

# =============================================================================
# Simple raster setup
# =============================================================================
threshold = 0.7
dem_plot = dem_data.copy().astype(float)
dem_plot = np.clip(dem_plot, 0, 1)
dem_plot = np.ma.masked_less(dem_plot, threshold)

# Truncate Greens so it only contains the colours from 0.7 to 1.0
base_cmap = plt.cm.Greens
greens_trunc = mpl.colors.ListedColormap(
    base_cmap(np.linspace(threshold, 1.0, 256))
)
greens_trunc.set_bad((0, 0, 0, 0))   # masked values transparent

# ============================= main panel
ax = plt.axes([x0, y0, xw, yh])

ax.set_xlim(X_MIN, X_MAX)
ax.set_ylim(Y_MIN, Y_MAX)

ctx.add_basemap(
    ax,
    source=ctx.providers.Esri.WorldImagery,
    crs=PLOT_CRS,
    attribution=False,
    zoom=BASEMAP_MAIN_ZOOM
)


flood.plot(ax=ax, edgecolor='black', facecolor='none', lw=0.8, alpha=0.4, zorder=10)
wdmz.plot(ax=ax, edgecolor='black', facecolor='none', lw=1.2, zorder=11)

ax.plot(df['Longitude_dd'], df['Latitude_dd'], marker='.', color='k', lw=0, ms=0.1)

ax.plot(
    [X_MIN_Z, X_MIN_Z, X_MAX_Z, X_MAX_Z, X_MIN_Z],
    [Y_MIN_Z, Y_MAX_Z, Y_MAX_Z, Y_MIN_Z, Y_MIN_Z],
    color='w', zorder=100
)
ax.text(133.85, -20.88, "(b)", fontsize=7, color='w', zorder=10e5)

ax.set_title('(a)', x=0.06, y=0.86, color='w')
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude", labelpad=0)

add_km_scalebar(
    ax, km=100, loc="lower right", text_size=8,
    bar_thickness_frac=0.006, color="w"
)

ax.text(134.56, -21.75, 'Central\nPlains',
        horizontalalignment='center', rotation=0,
        color='w', zorder=100, fontweight=500, fontsize=8)
ax.text(134.21, -20.55, 'Davenport\nRanges',
        horizontalalignment='center', rotation=0,
        color='w', zorder=100, fontweight=500, fontsize=8)
ax.text(133.85, -21.5, 'Southern\nRanges',
        horizontalalignment='center', rotation=0,
        color='w', zorder=100, fontweight=500, fontsize=8)

flood_legend = mpatches.Patch(
    edgecolor="black", facecolor="none", lw=0.8, alpha=0.5,
    label="Flood out zones"
)
wd_legend = mpatches.Patch(
    edgecolor="black", facecolor="none", lw=1.2,
    label="Western Davenport\nwater control district"
)

handles, labels = ax.get_legend_handles_labels()
handles.extend([wd_legend, flood_legend])
labels.extend(["Western Davenport\nwater control district", "Flood out zones"])

# ============================== zoom panel===========================================================================
ax3 = plt.axes([0.31, 0.24, 0.75, 0.68])

ax3.set_xlim(X_MIN_Z, X_MAX_Z)
ax3.set_ylim(Y_MIN_Z, Y_MAX_Z)

ctx.add_basemap(
    ax3,
    source=ctx.providers.Esri.WorldImagery,
    crs=PLOT_CRS,
    attribution=False,
    zoom=BASEMAP_ZOOM_ZOOM
)


im_zoom = ax3.imshow(
    dem_plot,
    extent=[dem_left, dem_right, dem_bottom, dem_top],
    origin='upper',
    cmap=greens_trunc,
    vmin=threshold,
    vmax=0.9,
    zorder=5
)


flood.plot(ax=ax3, edgecolor='black', facecolor='None', lw=0.8, alpha=0.5, zorder=10)
wdmz.plot(ax=ax3, edgecolor='black', facecolor='none', lw=1.2, zorder=11)

ax3.set_title('(b)', x=0.04, y=0.88, color='w', zorder=1e5)

ax3.plot(
    df['Longitude_dd'], df['Latitude_dd'],
    marker='.', color='k', lw=0, ms=1.5, label='Proposed borefield'
)


handles_z, labels_z = ax3.get_legend_handles_labels()
handles_z.extend([wd_legend, flood_legend])
labels_z.extend(["Western Davenport water control district", "Flood out zones"])

#ax3.plot([133.897,134.46],[-20.8706,-20.8706], 'k:', label='Transect', zorder =1e6)

ax3.legend(
    handles=handles_z, labels=labels_z, loc="upper right",
    ncol=1, frameon=False, handletextpad=0.5, fontsize=7,
    bbox_to_anchor=(-0.1, 0.1)
)


# Now get all handles (including transect)
handles_z, labels_z = ax3.get_legend_handles_labels()

# Add your custom legend entries
handles_z.extend([wd_legend, flood_legend])
labels_z.extend(["Western Davenport water control district", "Flood out zones"])

# Create legend
ax3.legend(
    handles=handles_z, labels=labels_z, loc="upper right",
    ncol=1, frameon=False, handletextpad=0.5, fontsize=7,
    bbox_to_anchor=(-0.1, 0.1)
)

#====== drawdown section

#drawdown_colors = ['#470000', '#750000', '#A30000', '#D10000','#FF0000','#FF2E2E','#FF5C5C' ].reverse()
# mask out values below the lowest contour threshold
dd_plot = np.where(dd_data >= min(drawdown_levels), dd_data, np.nan)

cs = ax3.contour(
    dd_xx,
    dd_yy,
    dd_plot,
    levels=drawdown_levels,
    linewidths=0.8,
    zorder=6
)

labels = ax3.clabel(
    cs,
    fmt='%d m',
    inline=True,
    inline_spacing =0.1,
    fontsize=7
)
#labels = label_every_contour(ax3, cs, fmt='%d m', fontsize=6)


for txt in labels:
    txt.set_fontweight('bold')


for label in ax3.xaxis.get_ticklabels()[::2]:
    label.set_visible(False)
for label in ax3.yaxis.get_ticklabels()[::2]:
    label.set_visible(False)
ax3.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))    
ax3.set_xlabel("Longitude")
ax3.set_ylabel("Latitude", labelpad=0)

add_km_scalebar(
    ax3, km=2, loc="lower right", text_size=8,
    bar_thickness_frac=0.008, color="w"
)


# Simple colorbar (vertical)
#cax = fig.add_axes([0.92, 0.24, 0.018, 0.7])
#cb = fig.colorbar(im_zoom, cax=cax, orientation='vertical', extend='both')
#cb.set_label('pGDE probability (-)')
#cb.set_ticks([0.7, 0.8, 0.9])
# Simple colorbar (horizontal)
cax = fig.add_axes([0.035, 0.1, 0.3, 0.03])
cb = fig.colorbar(im_zoom, cax=cax, orientation='horizontal', extend='both')
cb.set_label('pGDE probability (-)', labelpad=0)
cb.set_ticks([0.7, 0.8, 0.9])

# =============================================================================
# Save
# =============================================================================
plt.savefig(out_png, dpi=600)
plt.close()

print(f"Saved figure to: {os.path.join(out_folder, out_png)}")