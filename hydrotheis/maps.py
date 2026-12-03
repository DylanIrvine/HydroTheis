# drawdown maps. Satellite imagery (or a plain background), filled drawdown with contours, the
# bores, boundaries, towns and up to three polygon or line layers, scale bar and north arrow.
#
# geographic frames are drawn in longitude and latitude (EPSG:4326), like the Hydrochem Workbench
# map, from which the imagery, towns, layer, scale bar and north arrow code is taken. Local frames
# are drawn in x and y.
#
# hydrotheis/data/natural_earth_50m.gpkg: country and state outlines from Natural Earth
# (1:50m, public domain, naturalearthdata.com), coordinates rounded to 0.01 degrees

import io
import math
import os
import tempfile
import zipfile
from pathlib import Path

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator

from . import boundaries, plots

CM = plots.CM
NE_FILE = Path(__file__).resolve().parent / 'data' / 'natural_earth_50m.gpkg'

IMAGERY = 'Satellite imagery (Esri World Imagery)'
PLAIN = 'None (white background)'
BASEMAPS = [IMAGERY, PLAIN]

DEFAULT_TILES = 40
WARN_TILES = 60
MAX_TILES = 100
MAX_ZOOM = 18
TILE_TIMEOUT = 15

MAX_UPLOAD_MB = 20
MAX_VERTICES = 200_000
MAX_LAYERS = 3
CORNERS = ['Top left', 'Top right', 'Bottom left', 'Bottom right']
POLY_TYPES = ['zip', 'shp', 'shx', 'dbf', 'prj', 'cpg', 'gpkg', 'geojson', 'json', 'kml']
_SHP_PARTS = ('.shp', '.shx', '.dbf', '.prj', '.cpg')
_VECTOR = ('.shp', '.gpkg', '.geojson', '.json', '.kml')
NORTH_SIZE = 11

COLOURMAPS = ['YlOrRd', 'magma_r', 'viridis_r', 'Blues', 'cividis_r', 'Oranges']
LAYOUTS = ['Side by side', 'Stacked']


class MapError(ValueError):
    pass


class NeedsCRS(MapError):
    pass


class Upload:
    def __init__(self, name, data):
        self.name = name
        self.data = data

    def getvalue(self):
        return self.data


# %% towns
def towns_template_bytes():
    example = pd.DataFrame({'Name': ['Tennant Creek', 'Ali Curung', 'Alice Springs'],
                            'Lat': [-19.648, -21.017, -23.698], 'Lon': [134.190, 134.325, 133.880]})
    return example.to_csv(index=False).encode()


def read_towns(file):
    # csv (or xlsx) with Name, Lat, Lon in decimal degrees
    name = (getattr(file, 'name', '') or '').lower()
    raw = pd.read_excel(file, dtype=object) if name.endswith(('.xlsx', '.xls')) else pd.read_csv(file, dtype=object)
    raw.columns = [str(c).strip() for c in raw.columns]
    lower = {c.lower(): c for c in raw.columns}
    name_col = next((lower[k] for k in ('name', 'town', 'place', 'label') if k in lower), None)
    lat_col = next((lower[k] for k in ('lat', 'latitude', 'lat_dd', 'latitude_dd') if k in lower), None)
    lon_col = next((lower[k] for k in ('lon', 'long', 'longitude', 'lon_dd', 'longitude_dd') if k in lower), None)
    if name_col is None or lat_col is None or lon_col is None:
        raise MapError('The towns file needs the columns Name, Lat and Lon. Use the template.')
    out = pd.DataFrame({'Name': raw[name_col].fillna('').astype(str).str.strip(),
                        'Lat': pd.to_numeric(raw[lat_col], errors='coerce'),
                        'Lon': pd.to_numeric(raw[lon_col], errors='coerce')})
    out = out[out['Lat'].notna() & out['Lon'].notna() & (out['Name'] != '') & (out['Name'] != 'nan')]
    out = out[(out['Lat'].abs() <= 90) & (out['Lon'].abs() <= 180)]
    if out.empty:
        raise MapError('No rows in the towns file have a name with a latitude and longitude in decimal degrees.')
    return out.reset_index(drop=True)


# %% polygons and lines
def read_vector(files, epsg=None):
    # one polygon (or line) layer from the uploaded file(s), in longitude and latitude
    # files: a .zip holding a shapefile, the parts of a shapefile, or one .gpkg/.geojson/.kml
    # epsg: only used when the file does not say what its coordinates are
    import geopandas as gpd

    files = list(files) if isinstance(files, (list, tuple)) else [files]
    if not files:
        raise MapError('No file.')
    with tempfile.TemporaryDirectory() as tmp:
        total = 0
        for f in files:
            data = f.getvalue() if hasattr(f, 'getvalue') else f.read()
            fname = os.path.basename(getattr(f, 'name', 'upload'))
            total += len(data)
            if total > MAX_UPLOAD_MB * 1e6:
                raise MapError(f'The file is larger than {MAX_UPLOAD_MB} MB. Simplify it or cut it down first.')
            if fname.lower().endswith('.zip'):
                _unzip(data, tmp)
            else:
                with open(os.path.join(tmp, fname), 'wb') as out:
                    out.write(data)
        found = sorted(n for n in os.listdir(tmp) if n.lower().endswith(_VECTOR))
        if not found:
            raise MapError('No shapefile (.shp), GeoPackage, GeoJSON or KML was found in the upload.')
        path = os.path.join(tmp, found[0])
        if path.lower().endswith('.shp'):
            stem = os.path.splitext(found[0])[0].lower()
            have = {os.path.splitext(n)[1].lower() for n in os.listdir(tmp)
                    if os.path.splitext(n)[0].lower() == stem}
            missing = [e for e in ('.shx', '.dbf') if e not in have]
            if missing:
                raise MapError('A shapefile is several files. Missing: ' + ', '.join(missing) +
                               '. Upload them together (with the .prj), or as one .zip.')
        try:
            gdf = gpd.read_file(path)
        except Exception as exc:
            raise MapError(f'Could not read {found[0]}: {exc}')
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    if gdf.empty:
        raise MapError(f'{found[0]} has no shapes in it.')
    if gdf.crs is None:
        if epsg is None:
            raise NeedsCRS(f'{found[0]} does not say what its coordinates are (no .prj). Enter the EPSG code.')
        try:
            gdf = gdf.set_crs(epsg=int(epsg))
        except Exception:
            raise MapError(f'EPSG:{epsg} is not a known coordinate reference system.')
    source_crs = gdf.crs.to_string()
    try:
        gdf = gdf.to_crs(epsg=4326)
    except Exception as exc:
        raise MapError(f'Could not convert {found[0]} from {source_crs} to longitude and latitude: {exc}')
    gdf = gpd.GeoDataFrame(geometry=gdf.geometry.reset_index(drop=True), crs=4326)
    b = gdf.total_bounds
    if not np.all(np.isfinite(b)) or b[0] < -180.5 or b[2] > 180.5 or b[1] < -90.5 or b[3] > 90.5:
        raise MapError(f'After conversion from {source_crs} the shapes are not on the Earth. The coordinate '
                       'reference system of the file is probably wrong.')
    if int(gdf.geometry.count_coordinates().sum()) > MAX_VERTICES:
        gdf['geometry'] = gdf.geometry.simplify(max(b[2] - b[0], b[3] - b[1]) / 5000, preserve_topology=True)
    kinds = sorted({t.replace('Multi', '') for t in gdf.geom_type.unique()})
    info = f"{found[0]}: {len(gdf)} shape(s) ({', '.join(kinds).lower()}), converted from {source_crs}"
    return gdf, info


def _unzip(data, folder):
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise MapError('That .zip could not be opened.')
    size = 0
    for item in z.infolist():
        name = os.path.basename(item.filename)
        if item.is_dir() or not name.lower().endswith(_SHP_PARTS + _VECTOR) or name.startswith('.'):
            continue
        size += item.file_size
        if size > 10 * MAX_UPLOAD_MB * 1e6:
            raise MapError('The .zip is too large once unpacked.')
        with open(os.path.join(folder, name), 'wb') as out:
            out.write(z.read(item))


def natural_earth(extent=None):
    import geopandas as gpd
    if extent is None:
        return gpd.read_file(NE_FILE)
    w, e, s, n = extent
    return gpd.read_file(NE_FILE, bbox=(w, s, e, n))


# %% extent and imagery
def _km_per_deg_lon(lat):
    return 111.32 * max(math.cos(math.radians(lat)), 0.01)


def extent_width_km(extent):
    w, e, s, n = extent
    return (e - w) * _km_per_deg_lon(0.5 * (s + n))


def tile_counts(extent):
    import mercantile
    w, e, s, n = extent
    counts = {}
    for z in range(1, MAX_ZOOM + 1):
        counts[z] = sum(1 for _ in mercantile.tiles(w, s, e, n, [z]))
        if counts[z] > MAX_TILES:
            break
    return counts


def zoom_choices(extent):
    # (default zoom, lowest, highest, tiles at each zoom)
    counts = tile_counts(extent)
    allowed = [z for z, c in counts.items() if c <= MAX_TILES] or [1]
    default = max([z for z in allowed if counts[z] <= DEFAULT_TILES] or [allowed[0]])
    return default, max(min(allowed), default - 4), max(allowed), counts


def attribution():
    import contextily as ctx
    return 'Basemap: ' + ctx.providers.Esri.WorldImagery['attribution'].replace('(C)', '©').replace(' -- ', '. ')


def fetch_basemap(extent, zoom):
    # imagery for the extent, warped to longitude and latitude: (image, (west, east, south, north))
    import contextily as ctx
    w, e, s, n = extent
    counts = tile_counts(extent)
    if counts.get(zoom, MAX_TILES + 1) > MAX_TILES:
        raise MapError(f'Zoom {zoom} needs more than {MAX_TILES} tiles for this extent.')
    img, ext = ctx.bounds2img(w, s, e, n, zoom=zoom, source=ctx.providers.Esri.WorldImagery, ll=True,
                              n_connections=4, use_cache=False, max_retries=1, timeout=TILE_TIMEOUT)
    img, ext = ctx.warp_tiles(img, ext, t_crs='EPSG:4326')
    return np.ascontiguousarray(img), tuple(ext)


def plot_extent(frame, X, Y):
    # (west, east, south, north) of the grid in the plotting coordinates
    x0, x1 = X.min() - 0.5 * (X[0, 1] - X[0, 0]), X.max() + 0.5 * (X[0, 1] - X[0, 0])
    y0, y1 = Y.min() - 0.5 * (Y[1, 0] - Y[0, 0]), Y.max() + 0.5 * (Y[1, 0] - Y[0, 0])
    ex = np.r_[np.linspace(x0, x1, 21), np.full(21, x1), np.linspace(x1, x0, 21), np.full(21, x0)]
    ey = np.r_[np.full(21, y0), np.linspace(y0, y1, 21), np.full(21, y1), np.linspace(y1, y0, 21)]
    if frame.geographic:
        a, b = frame.to_lonlat(ex, ey)
    else:
        a, b = frame.from_calc(ex, ey)
    # the box around the grid outline (slightly curved in longitude and latitude)
    return float(a.min()), float(a.max()), float(b.min()), float(b.max())


# %% pieces of the figure
def _halo(colour, width=2.0):
    return [pe.withStroke(linewidth=width, foreground=colour)]


def nice_length(target):
    if target <= 0:
        return 1.0
    p = 10 ** math.floor(math.log10(target))
    return max(m * p for m in (1, 2, 5) if m * p <= target * 1.0001)


def _corner_xy(corner, dx, dy):
    x = dx if 'left' in corner else 1 - dx
    y = 1 - dy if corner.startswith('Top') else dy
    return x, y


def scale_bar(ax, extent, corner, fg, bg, geographic=True, unit_factor=1.0):
    # geographic: extent in degrees. Otherwise extent in input units of unit_factor metres
    w, e, s, n = extent
    if geographic:
        from pyproj import Geod
        lat0 = 0.5 * (s + n)
        km = nice_length(0.25 * extent_width_km(extent))
        lon2, _, _ = Geod(ellps='WGS84').fwd(0.5 * (w + e), lat0, 90.0, km * 1000.0)
        length = lon2 - 0.5 * (w + e)
    else:
        km = nice_length(0.25 * (e - w) * unit_factor / 1000.0)
        length = km * 1000.0 / unit_factor
    fx, fy = _corner_xy(corner, 0.05, 0.06 if corner.startswith('Bottom') else 0.12)
    x1 = w + fx * (e - w) if 'right' in corner else w + fx * (e - w) + length
    x0 = x1 - length
    y = s + fy * (n - s)
    ax.plot([x0, x1], [y, y], color=fg, lw=2.2, solid_capstyle='butt', zorder=25,
            path_effects=[pe.Stroke(linewidth=3.8, foreground=bg), pe.Normal()])
    label = f'{km:g} km' if km >= 1 else f'{km * 1000:g} m'
    ax.annotate(label, (0.5 * (x0 + x1), y), xytext=(0, 3), textcoords='offset points', ha='center',
                va='bottom', color=fg, fontsize=7, zorder=25, path_effects=_halo(bg))


def north_arrow(ax, corner, fg, bg):
    x, y = _corner_xy(corner, 0.07, 0.12 if corner.startswith('Top') else 0.20)
    ax.plot([x], [y], transform=ax.transAxes, ls='', marker='^', ms=NORTH_SIZE, mfc=fg, mec=bg, mew=0.9,
            zorder=25, clip_on=False)
    ax.annotate('N', (x, y), xycoords='axes fraction', xytext=(0, 0.5 * NORTH_SIZE + 2),
                textcoords='offset points', ha='center', va='bottom', color=fg, fontsize=9, zorder=25,
                path_effects=_halo(bg))


# %% contour levels
def parse_levels(text):
    # contour levels typed by the user ('0.5, 1, 2, 5'): sorted, unique. Returns (levels, message)
    parts = [p for p in str(text or '').replace(';', ',').replace(' ', ',').split(',') if p]
    vals, bad = [], []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            bad.append(p)
            continue
        if np.isfinite(v) and v != 0 and v not in vals:
            vals.append(v)
        elif not np.isfinite(v):
            bad.append(p)
    msg = ('Not used (not a number, or zero): ' + ', '.join(bad) + '.') if bad else ''
    return sorted(vals), msg


def auto_levels(vmax, n_max=9):
    # 1-2-5 levels up to the largest drawdown, at most n_max of them
    if not np.isfinite(vmax) or vmax <= 0:
        return [1.0]
    top = 10 ** math.floor(math.log10(vmax))
    seq = []
    p = top
    while len(seq) < 40:
        for m in (5, 2, 1):
            v = m * p
            if v <= vmax:
                seq.append(v)
        p /= 10
    seq = sorted(set(round(v, 12) for v in seq))
    return seq[-n_max:]


def colour_norm(levels, cmap_name, negative=False):
    # discrete colours for the bands between levels; values below the first level are not filled
    lv = list(levels)
    if negative:
        neg = [-v for v in reversed(lv)]
        bounds = neg + lv
        cmap = matplotlib.colormaps['RdBu_r'].resampled(len(bounds) + 1)
        return bounds, cmap, mcolors.BoundaryNorm(bounds, cmap.N, extend='both')
    base = matplotlib.colormaps[cmap_name]
    cols = base(np.linspace(0.12, 0.95, len(lv)))
    cmap = mcolors.ListedColormap(cols).with_extremes(over=cols[-1])
    bounds = lv + [lv[-1] * 1e6]
    return lv, cmap, mcolors.BoundaryNorm(bounds, cmap.N)


# %% the maps
def drawdown_maps(fields, titles, frame, X, Y, levels, dd_unit='m', dd_factor=1.0, cmap_name='YlOrRd',
                  basemap=None, bores=(), lines=(), towns=None, polys=(), alpha=0.65, layout='Side by side',
                  scale_corner='Bottom right', north_corner='Top right', labels=False, credit='',
                  contour_labels=True, width_cm=18.0, marker_size=12):
    # fields: list of 2D drawdown arrays (m) on the grid X, Y (calculation metres)
    # bores: list of (name, x, y) in calculation metres; lines: boundaries.Line objects
    # basemap: (image, (w, e, s, n)) or None
    n = len(fields)
    geo = frame.geographic
    if geo:
        A, B = frame.to_lonlat(X, Y)
    else:
        A, B = frame.from_calc(X, Y)
    extent = plot_extent(frame, X, Y)
    w, e, s, nn = extent
    k = _km_per_deg_lon(0.5 * (s + nn)) / 110.57 if geo else 1.0
    ratio = (nn - s) / ((e - w) * k)              # height / width of each panel
    dark = basemap is not None
    fg, bg = ('white', 'black') if dark else ('black', 'white')
    line_col = 'white' if dark else '0.15'

    stacked = layout == 'Stacked' and n > 1
    left, right, gap = 1.6, 0.4, 0.5
    if stacked:
        pw = width_cm - left - right
        ph = pw * ratio
        if ph > 9.0:
            ph = 9.0
            pw = ph / ratio
        rows, cols = n, 1
    else:
        pw = (width_cm - left - right - gap * (n - 1)) / n
        ph = pw * ratio
        rows, cols = 1, n
    top_pad, below = 0.7, 2.3
    fig_h = top_pad + rows * ph + (rows - 1) * (gap + 0.4) + below
    fig = Figure(figsize=(width_cm * CM, fig_h * CM), dpi=150)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    FigureCanvasAgg(fig)

    lv = [v * dd_factor for v in levels]          # levels in metres
    has_neg = any(np.nanmin(f) < -lv[0] for f in fields if np.isfinite(np.nanmin(f)))
    bounds, cmap, norm = colour_norm(lv, cmap_name, negative=has_neg)

    axes = []
    with matplotlib.rc_context(plots.STYLE):
        for i, F in enumerate(fields):
            r, c = (i, 0) if stacked else (0, i)
            x0 = left + c * (pw + gap)
            y0 = below + (rows - 1 - r) * (ph + gap + 0.4)
            ax = fig.add_axes([x0 / width_cm, y0 / fig_h, pw / width_cm, ph / fig_h])
            axes.append(ax)
            if dark:
                img, (iw, ie, is_, in_) = basemap
                ax.imshow(img, extent=(iw, ie, is_, in_), origin='upper', aspect='auto', interpolation='bilinear',
                          zorder=0)
            elif geo and extent_width_km(extent) > 100:
                ne = natural_earth(extent)
                if len(ne):
                    ne.plot(ax=ax, facecolor='none', edgecolor='0.7', linewidth=0.4, aspect=None, zorder=1)
            Fm = np.ma.masked_invalid(F)
            if has_neg:
                ax.contourf(A, B, Fm, levels=bounds, cmap=cmap, norm=norm, alpha=alpha, extend='both', zorder=2)
            else:
                ax.contourf(A, B, Fm, levels=bounds + [max(np.nanmax(F), bounds[-1]) * 2 + 1], cmap=cmap, norm=norm,
                            alpha=alpha, zorder=2)
            cl = sorted(set(bounds))
            try:
                cs = ax.contour(A, B, Fm, levels=cl, colors=line_col, linewidths=0.5, zorder=3)
                if contour_labels and cs.allsegs and any(len(sg) for sg in cs.allsegs):
                    txt = ax.clabel(cs, fmt=lambda v: f'{v / dd_factor:g}', fontsize=6, inline=True,
                                    inline_spacing=2)
                    for t_ in txt:
                        t_.set_color(fg)
                        t_.set_path_effects(_halo(bg, 1.6))
            except ValueError:
                pass
            # boundaries: the infinite line, clipped by the axes
            for line in lines:
                L = 4.0 * (np.ptp(X) + np.ptp(Y)) + 1.0
                xs = np.linspace(line.x1 - L * line.dx, line.x1 + L * line.dx, 400)
                ys = np.linspace(line.y1 - L * line.dy, line.y1 + L * line.dy, 400)
                la, lb = frame.to_lonlat(xs, ys) if geo else frame.from_calc(xs, ys)
                st = plots.BOUNDARY_STYLE[line.kind]
                ax.plot(la, lb, color=st['color'], lw=2.0, zorder=6,
                        path_effects=[pe.Stroke(linewidth=3.4, foreground='white'), pe.Normal()])
            if bores:
                bx = np.array([b[1] for b in bores])
                by = np.array([b[2] for b in bores])
                ba, bb = frame.to_lonlat(bx, by) if geo else frame.from_calc(bx, by)
                ax.scatter(ba, bb, s=marker_size, marker='o', color='black', edgecolors='white', linewidths=0.6,
                           zorder=10)
                if labels and len(bores) <= 40:
                    for (name, _, _), a_, b_ in zip(bores, ba, bb):
                        ax.annotate(name, (a_, b_), xytext=(3, 3), textcoords='offset points', fontsize=5.5,
                                    color=fg, zorder=12, path_effects=_halo(bg, 1.5))
            for kk, layer in enumerate(polys):
                gdf = layer['gdf']
                is_line = gdf.geom_type.str.contains('Line')
                if (~is_line).any():
                    gdf[~is_line].plot(ax=ax, facecolor=mcolors.to_rgba(layer['face'], layer['alpha']),
                                       edgecolor=layer['edge'], linewidth=layer['width'], aspect=None,
                                       zorder=5 + 0.1 * kk)
                if is_line.any():
                    gdf[is_line].plot(ax=ax, color=layer['edge'], linewidth=layer['width'], aspect=None,
                                      zorder=5 + 0.1 * kk)
            n_towns = 0
            if towns is not None and len(towns) and geo:
                t = towns[(towns['Lon'] >= w) & (towns['Lon'] <= e) & (towns['Lat'] >= s) & (towns['Lat'] <= nn)]
                n_towns = len(t)
                ax.plot(t['Lon'], t['Lat'], ls='', marker='s', ms=3, mfc='black', mec='white', mew=0.6, zorder=20)
                for _, row in t.iterrows():
                    lft = row['Lon'] > w + 0.75 * (e - w)
                    ax.annotate(row['Name'], (row['Lon'], row['Lat']), xytext=(-3 if lft else 3, 3),
                                textcoords='offset points', ha='right' if lft else 'left', fontsize=6,
                                color='black', zorder=21, path_effects=_halo('white', 2.0))
            ax.set_xlim(w, e)
            ax.set_ylim(s, nn)
            ax.set_aspect('auto')
            for sp in ax.spines.values():
                sp.set_visible(True)
            span = e - w
            if geo:
                dec = 0 if span > 8 else 1 if span > 0.8 else 2 if span > 0.08 else 3
                fmt = FuncFormatter(lambda v, _, d=dec: f'{v:.{d}f}')
            else:
                fmt = FuncFormatter(lambda v, _: f'{v:,.0f}' if span > 20 else f'{v:g}')
            for axis in (ax.xaxis, ax.yaxis):
                axis.set_major_locator(MaxNLocator(nbins=3 if (n > 1 and not stacked) else 5,
                                                   steps=[1, 2, 2.5, 5, 10]))
                axis.set_major_formatter(fmt)
            if c == 0:
                ax.set_ylabel('Latitude' if geo else 'y')
            else:
                ax.tick_params(labelleft=False)
            if r == rows - 1:
                ax.set_xlabel('Longitude' if geo else 'x')
            else:
                ax.tick_params(labelbottom=False)
            ax.set_title(titles[i], loc='left', fontsize=8, pad=3)
            if i == 0:
                scale_bar(ax, extent, scale_corner, fg, bg, geographic=geo,
                          unit_factor=1.0 if geo else frame.length_factor)
                north_arrow(ax, north_corner, fg, bg)

        # colour bar and legend below the panels
        cax = fig.add_axes([left / width_cm, 0.75 / fig_h, 0.45 * (width_cm - left - right) / width_cm,
                            0.28 / fig_h])
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        if has_neg:
            cb = fig.colorbar(sm, cax=cax, orientation='horizontal', extend='both')
            shown = bounds
        else:
            # the last band is everything above the highest level
            top = bounds[-1] + (bounds[-1] - bounds[-2] if len(bounds) > 1 else bounds[-1])
            cb = fig.colorbar(sm, cax=cax, orientation='horizontal', boundaries=bounds + [top],
                              values=bounds, spacing='uniform')
            shown = bounds
        cb.set_ticks(shown)
        cb.set_ticklabels([f'{v / dd_factor:g}' for v in shown])
        cb.ax.tick_params(labelsize=7)
        cb.set_label(f'Drawdown ({dd_unit})' + ('; negative is a rise' if has_neg else ''), fontsize=8)
        handles = [Line2D([], [], ls='', marker='o', mfc='black', mec='0.6', mew=0.6, ms=4, label='Pumping bore')]
        for kind in sorted({ln.kind for ln in lines}):
            handles.append(Line2D([], [], color=plots.BOUNDARY_STYLE[kind]['color'], lw=2.0,
                                  label=f'{kind} boundary'))
        if towns is not None and len(towns) and geo:
            handles.append(Line2D([], [], ls='', marker='s', mfc='black', mec='0.6', mew=0.6, ms=3.5, label='Town'))
        for layer in polys:
            if layer['gdf'].geom_type.str.contains('Line').all():
                handles.append(Line2D([], [], color=layer['edge'], lw=layer['width'], label=layer['label']))
            else:
                handles.append(Patch(facecolor=mcolors.to_rgba(layer['face'], layer['alpha']),
                                     edgecolor=layer['edge'], linewidth=layer['width'], label=layer['label']))
        fig.legend(handles=handles, loc='lower left',
                   bbox_to_anchor=((left + 0.52 * (width_cm - left - right)) / width_cm, 0.35 / fig_h),
                   ncols=2 if len(handles) > 3 else 1, fontsize=7, borderaxespad=0, handlelength=1.6)
        if credit:
            fig.text(0.99, 0.12 / fig_h, credit, ha='right', va='bottom', fontsize=5, color='0.45')
    return fig
