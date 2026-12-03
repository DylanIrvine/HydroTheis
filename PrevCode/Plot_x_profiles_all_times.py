# -*- coding: utf-8 -*-
"""
Created on Tue Apr  7 07:15:55 2026

@author: dirvine
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer

#%% user settings
folder_0p01 = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\S=0p01'
folder_0p04 = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\S=0p04'
folder_0p17 = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis\S=0p17' 
out_folder = r'C:\Users\dirvine\OneDrive - Charles Darwin University\Projects\NWGA_WesternDavs\Analyses\Theis'

fnameout = 'Drawdown_x_t_all_1_30_y.png'

figx = 17.5
figy = 12.0
x0 = 0.07
y0 = 0.1 
xw = 0.57
xw2 = 0.26
yh = 0.24
xs = 0.07
ys = 0.07


#%% plot style
plt.style.use('default')
plt.rc("axes", linewidth=0.5)
plt.rcParams.update({'font.size': 8})
plt.rcParams.update({'legend.labelspacing': 0.1})
plt.matplotlib.rc('font', **{'sans-serif': 'Arial', 'family': 'sans-serif'})
plt.rcParams['lines.linewidth'] = 1
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'

#%% load and prepare

os.chdir(folder_0p01)
y01_S0p01 = pd.read_csv('slice_x_t_1_years.csv')
y05_S0p01 = pd.read_csv('slice_x_t_5_years.csv')
y10_S0p01 = pd.read_csv('slice_x_t_10_years.csv')
y20_S0p01 = pd.read_csv('slice_x_t_20_years.csv')
y30_S0p01 = pd.read_csv('slice_x_t_30_years.csv')
print('here')

os.chdir(folder_0p04)
y01_S0p04 = pd.read_csv('slice_x_t_1_years.csv')
y05_S0p04 = pd.read_csv('slice_x_t_5_years.csv')
y10_S0p04 = pd.read_csv('slice_x_t_10_years.csv')
y20_S0p04 = pd.read_csv('slice_x_t_20_years.csv')
y30_S0p04 = pd.read_csv('slice_x_t_30_years.csv')

os.chdir(folder_0p17)
y01_S0p17 = pd.read_csv('slice_x_t_1_years.csv')
y05_S0p17 = pd.read_csv('slice_x_t_5_years.csv')
y10_S0p17 = pd.read_csv('slice_x_t_10_years.csv')
y20_S0p17 = pd.read_csv('slice_x_t_20_years.csv')
y30_S0p17 = pd.read_csv('slice_x_t_30_years.csv')

os.chdir(out_folder)

#%% and convert the x-axis
# create a copy of a dataframe to add a northing value to.
dfn = y01_S0p01.copy() 
dfn["Northings"] = 7692276.193 # pseudo value, not used in plot, but requied for conversion 7692276.193


# transform
transformer = Transformer.from_crs(32753, 4326, always_xy=True)
lons, lats = transformer.transform(dfn["Easting"].values, dfn["Northings"].values)

dfn["Longitude"] = lons
dfn["Latitude"] = lats


#%% plot

zoom_xmin, zoom_xmax = 134.3, 134.36
zoom_ymin, zoom_ymax = 0, 20
pad = 0.005  # adjust as needed

fig = plt.figure(figsize=(figx/2.54, figy/2.54))

#==== top
ax1 = plt.axes([x0, y0+(2.0*(yh+ys)), xw, yh])
ax1.tick_params(axis='both', direction='inout')
#ax.tick_params()
plt.plot(dfn['Longitude'],y01_S0p01['Drawdown_m'], label = 't = 1')
plt.plot(dfn['Longitude'],y05_S0p01['Drawdown_m'], label = 't = 5')
plt.plot(dfn['Longitude'],y10_S0p01['Drawdown_m'], label = 't = 10')
plt.plot(dfn['Longitude'],y20_S0p01['Drawdown_m'], label = 't = 20')
plt.plot(dfn['Longitude'],y30_S0p01['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
#ax1.axvspan(zoom_xmin, zoom_xmax, ymin=0.8, ymax=1.0, color='0.8', alpha=0.5, lw=0)
plt.ylim(150,0)
plt.xticks([133.9,133.95,134,134.05,134.1,134.15,134.2,134.25,134.3,134.35])
plt.legend(frameon=False, loc='upper left', ncol = 5, bbox_to_anchor =(0.15,1.22))
plt.title('(a) $S$ = 0.01', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

#Box for zoom 
from matplotlib.patches import Rectangle
rect = Rectangle(
    (zoom_xmin, zoom_ymin),
    (zoom_xmax - zoom_xmin) + pad,
    zoom_ymax - zoom_ymin,
    linewidth=0.8,
    edgecolor='none',
    facecolor='0.9'
)
ax1.add_patch(rect)


#==== top zoom
ax1b = plt.axes([x0+xw+xs, y0+(2.0*(yh+ys)), xw2, yh])
ax1b.tick_params(axis='both', direction='inout')
ax1b.set_facecolor('0.9')
plt.plot(dfn['Longitude'],y01_S0p01['Drawdown_m'], label = 't = 1')
plt.plot(dfn['Longitude'],y05_S0p01['Drawdown_m'], label = 't = 5')
plt.plot(dfn['Longitude'],y10_S0p01['Drawdown_m'], label = 't = 10')
plt.plot(dfn['Longitude'],y20_S0p01['Drawdown_m'], label = 't = 20')
plt.plot(dfn['Longitude'],y30_S0p01['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
plt.ylim(20,0)
plt.xticks([134.3,134.31,134.32,134.33,134.34, 134.35, 134.36],['134.30','','134.32','','134.34', '', '134.36'])
plt.xlim(134.3)
ax1b.set_title('(b) $S$ = 0.01', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')


#==== mid
ax2 = plt.axes([x0, y0+(1.0*(yh+ys)), xw, yh])
ax2.tick_params(axis='both', direction='inout')
plt.plot(dfn['Longitude'],y01_S0p04['Drawdown_m'], label = 't = 1 year')
plt.plot(dfn['Longitude'],y05_S0p04['Drawdown_m'], label = 't = 5 years')
plt.plot(dfn['Longitude'],y10_S0p04['Drawdown_m'], label = 't = 10 years')
plt.plot(dfn['Longitude'],y20_S0p04['Drawdown_m'], label = 't = 20 years')
plt.plot(dfn['Longitude'],y30_S0p04['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
plt.ylim(150,0)
plt.ylabel('Drawdown (m)')
plt.title('(b) $S$ = 0.04', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

#Box for zoom 
from matplotlib.patches import Rectangle
rect = Rectangle(
    (zoom_xmin, zoom_ymin),
    (zoom_xmax - zoom_xmin) + pad,
    zoom_ymax - zoom_ymin,
    linewidth=0.8,
    edgecolor='none',
    facecolor='0.9'
)
ax2.add_patch(rect)
plt.title('(c) $S$ = 0.04', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

#==== mid zoom
ax2b = plt.axes([x0+xw+xs, y0+(1.0*(yh+ys)), xw2, yh])
ax2b.tick_params(axis='both', direction='inout')
ax2b.set_facecolor('0.9')
plt.plot(dfn['Longitude'],y01_S0p04['Drawdown_m'], label = 't = 1')
plt.plot(dfn['Longitude'],y05_S0p04['Drawdown_m'], label = 't = 5')
plt.plot(dfn['Longitude'],y10_S0p04['Drawdown_m'], label = 't = 10')
plt.plot(dfn['Longitude'],y20_S0p04['Drawdown_m'], label = 't = 20')
plt.plot(dfn['Longitude'],y30_S0p04['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
plt.ylim(20,0)
plt.xticks([134.3,134.31,134.32,134.33,134.34, 134.35, 134.36],['134.30','','134.32','','134.34', '', '134.36'])
plt.xlim(134.3)
plt.title('(d) $S$ = 0.04', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

#==== bot
ax3 = plt.axes([x0, y0+(-.0*(yh+ys)), xw, yh])
ax3.tick_params(axis='both', direction='inout')
plt.plot(dfn['Longitude'],y01_S0p17['Drawdown_m'], label = 't = 1 year')
plt.plot(dfn['Longitude'],y05_S0p17['Drawdown_m'], label = 't = 5 years')
plt.plot(dfn['Longitude'],y10_S0p17['Drawdown_m'], label = 't = 10 years')
plt.plot(dfn['Longitude'],y20_S0p17['Drawdown_m'], label = 't = 20 years')
plt.plot(dfn['Longitude'],y30_S0p17['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
plt.ylim(150,0)
plt.xlabel('Longitude through centre of borefields')
plt.title('(e) $S$ = 0.17', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

#Box for zoom 
from matplotlib.patches import Rectangle
rect = Rectangle(
    (zoom_xmin, zoom_ymin),
    (zoom_xmax - zoom_xmin) + pad,
    zoom_ymax - zoom_ymin,
    linewidth=0.8,
    edgecolor='none',
    facecolor='0.9'
)
ax3.add_patch(rect)


#==== bot zoom
ax3b = plt.axes([x0+xw+xs, y0+(0.0*(yh+ys)), xw2, yh])
ax3b.tick_params(axis='both', direction='inout')
ax3b.set_facecolor('0.9')
plt.plot(dfn['Longitude'],y01_S0p17['Drawdown_m'], label = 't = 1')
plt.plot(dfn['Longitude'],y05_S0p17['Drawdown_m'], label = 't = 5')
plt.plot(dfn['Longitude'],y10_S0p17['Drawdown_m'], label = 't = 10')
plt.plot(dfn['Longitude'],y20_S0p17['Drawdown_m'], label = 't = 20')
plt.plot(dfn['Longitude'],y30_S0p17['Drawdown_m'], label = 't = 30 years')
plt.xlim(dfn['Longitude'].min(), dfn['Longitude'].max())
plt.ylim(20,0)
plt.xticks([134.3,134.31,134.32,134.33,134.34, 134.35, 134.36],['134.30','','134.32','','134.34', '', '134.36'])
plt.xlim(134.3)
plt.title('(f) $S$ = 0.17', x = 0.99, y = 0.02, fontsize=8, horizontalalignment='right')

plt.savefig(fnameout, dpi=600)
plt.close()

