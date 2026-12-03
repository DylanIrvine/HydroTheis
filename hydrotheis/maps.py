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
MAIN = 'Large main map, smaller percentile maps beside it'
ROW = 'Three equal maps, side by side'
STACK = 'Three equal maps, stacked'
LAYOUTS = [MAIN, ROW, STACK]
LOCATOR = ['Country', 'State or province', 'Set by hand', 'Off']
LOCATOR_RED = '#CC004C'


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


# %% locator map
def locator_region(extent, level='Country', bounds=None):
    # (west, east, south, north) for the locator map.
    # bounds: set by hand (west, east, south, north in degrees); used as given, widened only to hold the map.
    # Otherwise the country (or state) that holds the middle of the map: its main landmass plus any other part
    # that is at least 0.5% of its area and lies near it (so Tasmania stays with Australia, but Alaska is not
    # drawn with the lower 48), a little padded. Falls back to a box 12 times the size of the map if the
    # middle of the map is not on land
    from shapely.geometry import Point
    w, e, s, n = extent
    cx, cy = 0.5 * (w + e), 0.5 * (s + n)
    if bounds is not None:
        rw_, re_, rs, rn = bounds
        return (max(min(rw_, w), -180.0), min(max(re_, e), 180.0), max(min(rs, s), -89.9), min(max(rn, n), 89.9))
    want = 'country' if level == 'Country' else 'state'
    region = None
    try:
        ne = natural_earth((cx - 0.01, cx + 0.01, cy - 0.01, cy + 0.01))
        ne = ne[ne['level'] == want]
        pt = Point(cx, cy)
        for geom in ne.geometry:
            parts = list(getattr(geom, 'geoms', [geom]))
            home = next((p for p in parts if p.contains(pt)), None)
            if home is None:
                continue
            x0, y0, x1, y1 = home.bounds
            dx, dy = 0.25 * (x1 - x0), 0.25 * (y1 - y0)
            for p in parts:
                if p is home or p.area < 0.005 * home.area:
                    continue
                px0, py0, px1, py1 = p.bounds
                if px1 >= x0 - dx and px0 <= x1 + dx and py1 >= y0 - dy and py0 <= y1 + dy:
                    x0, y0, x1, y1 = min(x0, px0), min(y0, py0), max(x1, px1), max(y1, py1)
            region = (x0, y0, x1, y1)
            break
    except Exception:
        region = None
    if region is None:
        half_x, half_y = 6 * (e - w), 6 * (n - s)
        rw_, rs, re_, rn = cx - half_x, cy - half_y, cx + half_x, cy + half_y
    else:
        rw_, rs, re_, rn = region
        rw_, rs, re_, rn = min(rw_, w), min(rs, s), max(re_, e), max(rn, n)
    px, py = 0.06 * (re_ - rw_), 0.06 * (rn - rs)
    return (max(rw_ - px, -180.0), min(re_ + px, 180.0), max(rs - py, -89.9), min(rn + py, 89.9))


def draw_locator(ax, extent, region):
    # land in grey with state lines, the map extent as a red box (or a red square if too small to see)
    w, e, s, n = region
    ne = natural_earth(region)
    land = ne[ne['level'] == 'country']
    states = ne[ne['level'] == 'state']
    ax.set_facecolor('#EAF2F8')
    if len(land):
        land.plot(ax=ax, facecolor='0.9', edgecolor='0.45', linewidth=0.3, aspect=None, zorder=1)
    if len(states):
        states.plot(ax=ax, facecolor='none', edgecolor='0.62', linewidth=0.25, aspect=None, zorder=2)
    mw, me, ms, mn = extent
    from matplotlib.patches import Rectangle
    if (me - mw) < 0.04 * (e - w):
        ax.plot([0.5 * (mw + me)], [0.5 * (ms + mn)], marker='s', ms=4, mfc='none', mec=LOCATOR_RED, mew=1.2,
                zorder=5)
    else:
        ax.add_patch(Rectangle((mw, ms), me - mw, mn - ms, facecolor='none', edgecolor=LOCATOR_RED, linewidth=1.0,
                               zorder=5))
    ax.set_xlim(w, e)
    ax.set_ylim(s, n)
    ax.set_aspect(1.0 / max(math.cos(math.radians(0.5 * (s + n))), 0.05), adjustable='box', anchor='NW')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.6)


# %% one map panel
def _panel(ax, F, A, B, extent, frame, X, Y, style, small=False, first=False, ylabels=True, xlabels=True):
    st = style
    w, e, s, nn = extent
    geo = frame.geographic
    if st['basemap'] is not None:
        img, (iw, ie, is_, in_) = st['basemap']
        ax.imshow(img, extent=(iw, ie, is_, in_), origin='upper', aspect='auto', interpolation='bilinear', zorder=0)
    elif geo and extent_width_km(extent) > 100:
        ne = natural_earth(extent)
        if len(ne):
            ne.plot(ax=ax, facecolor='none', edgecolor='0.7', linewidth=0.4, aspect=None, zorder=1)
    Fm = np.ma.masked_invalid(F)
    bounds, cmap, norm = st['bounds'], st['cmap'], st['norm']
    if np.isfinite(np.nanmax(F)) if np.size(F) else False:
        if st['has_neg']:
            ax.contourf(A, B, Fm, levels=bounds, cmap=cmap, norm=norm, alpha=st['alpha'], extend='both', zorder=2)
        else:
            ax.contourf(A, B, Fm, levels=bounds + [max(float(np.nanmax(F)), bounds[-1]) * 2 + 1], cmap=cmap,
                        norm=norm, alpha=st['alpha'], zorder=2)
        try:
            cs = ax.contour(A, B, Fm, levels=sorted(set(bounds)), colors=st['line_col'],
                            linewidths=0.4 if small else 0.5, zorder=3)
            if st['contour_labels'] and any(len(sg) for sg in cs.allsegs):
                txt = ax.clabel(cs, fmt=lambda v: f"{v / st['dd_factor']:g}", fontsize=5 if small else 6,
                                inline=True, inline_spacing=2)
                for t_ in txt:
                    t_.set_color(st['fg'])
                    t_.set_path_effects(_halo(st['bg'], 1.4))
        except ValueError:
            pass
    for line in st['lines']:
        L = 4.0 * (np.ptp(X) + np.ptp(Y)) + 1.0
        xs = np.linspace(line.x1 - L * line.dx, line.x1 + L * line.dx, 400)
        ys = np.linspace(line.y1 - L * line.dy, line.y1 + L * line.dy, 400)
        la, lb = frame.to_lonlat(xs, ys) if geo else frame.from_calc(xs, ys)
        col = plots.BOUNDARY_STYLE[line.kind]['color']
        ax.plot(la, lb, color=col, lw=1.4 if small else 2.0, zorder=6,
                path_effects=[pe.Stroke(linewidth=2.6 if small else 3.4, foreground='white'), pe.Normal()])
    for kk, layer in enumerate(st['polys']):
        gdf = layer['gdf']
        is_line = gdf.geom_type.str.contains('Line')
        if (~is_line).any():
            gdf[~is_line].plot(ax=ax, facecolor=mcolors.to_rgba(layer['face'], layer['alpha']),
                               edgecolor=layer['edge'], linewidth=layer['width'] * (0.7 if small else 1.0),
                               aspect=None, zorder=5 + 0.1 * kk)
        if is_line.any():
            gdf[is_line].plot(ax=ax, color=layer['edge'], linewidth=layer['width'] * (0.7 if small else 1.0),
                              aspect=None, zorder=5 + 0.1 * kk)
    if st['bores']:
        bx = np.array([b[1] for b in st['bores']])
        by = np.array([b[2] for b in st['bores']])
        ba, bb = frame.to_lonlat(bx, by) if geo else frame.from_calc(bx, by)
        ax.scatter(ba, bb, s=st['marker_size'] * (0.5 if small else 1.0), marker='o', color='black',
                   edgecolors='white', linewidths=0.5, zorder=10)
        if st['labels'] and not small and len(st['bores']) <= 40:
            for (name, _, _), a_, b_ in zip(st['bores'], ba, bb):
                ax.annotate(name, (a_, b_), xytext=(3, 3), textcoords='offset points', fontsize=5.5,
                            color=st['fg'], zorder=12, path_effects=_halo(st['bg'], 1.5))
    towns = st['towns']
    if towns is not None and len(towns) and geo:
        t = towns[(towns['Lon'] >= w) & (towns['Lon'] <= e) & (towns['Lat'] >= s) & (towns['Lat'] <= nn)]
        ax.plot(t['Lon'], t['Lat'], ls='', marker='s', ms=2 if small else 3, mfc='black', mec='white', mew=0.5,
                zorder=20)
        if not small:
            for _, row in t.iterrows():
                lft = row['Lon'] > w + 0.75 * (e - w)
                ax.annotate(row['Name'], (row['Lon'], row['Lat']), xytext=(-3 if lft else 3, 3),
                            textcoords='offset points', ha='right' if lft else 'left', fontsize=6, color='black',
                            zorder=21, path_effects=_halo('white', 2.0))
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
        axis.set_major_locator(MaxNLocator(nbins=3 if small else 5, steps=[1, 2, 2.5, 5, 10]))
        axis.set_major_formatter(fmt)
    if small:
        ax.tick_params(labelsize=6)
    if ylabels:
        ax.set_ylabel('Latitude' if geo else 'y', fontsize=7 if small else 8)
    else:
        ax.tick_params(labelleft=False)
    if xlabels and not small:
        ax.set_xlabel('Longitude' if geo else 'x', fontsize=8)
    elif not xlabels:
        ax.tick_params(labelbottom=False)
    if first:
        scale_bar(ax, extent, st['scale_corner'], st['fg'], st['bg'], geographic=geo,
                  unit_factor=1.0 if geo else frame.length_factor)
        north_arrow(ax, st['north_corner'], st['fg'], st['bg'])


# %% the figure
CB_W, CB_LABEL = 0.32, 1.5      # vertical colour bar width, and room for its ticks and label (cm)


def _locator_ratio(region):
    rk = _km_per_deg_lon(0.5 * (region[2] + region[3])) / 110.57
    r = (region[3] - region[2]) / max((region[1] - region[0]) * rk, 1e-9)
    return min(max(r, 0.35), 1.4)


def _layout(layout, uncertain, ratio, loc_ratio, width_cm, has_legend_rows):
    # boxes in cm, (x, y from the top, width, height): maps in the order main, low, high; the locator
    # (or None); the vertical colour bar; the top-left corner of the legend; and the height of the figure.
    # The main map (input T and S) always comes first: the large one, the left one or the top one
    left, right, gap, title_h, ticks = 1.5, 0.3, 0.55, 0.45, 1.25
    use_loc = loc_ratio is not None
    out = dict(small=[False, True, True] if (uncertain and layout == MAIN) else [False] * 3)
    if not uncertain:
        col_w = 4.2
        wm = width_cm - left - right - gap - col_w
        hm = wm * ratio
        if hm > 13.0:
            hm, wm = 13.0, 13.0 / ratio
        xr = left + wm + gap
        out['maps'] = [(left, title_h, wm, hm)]
        y = title_h
        if use_loc:
            lh = col_w * loc_ratio
            out['loc'] = (xr, y, col_w, lh)
            y += lh + 0.6
        else:
            out['loc'] = None
        cb_h = min(max(hm - (y - title_h) - 0.2, 3.0), 6.5)
        out['cbar'] = (xr, y, CB_W, cb_h)
        out['legend'] = (xr, y + cb_h + 0.5)
        bottom = max(title_h + hm + ticks, y + cb_h + 0.5 + 0.45 * has_legend_rows + 0.3)
        out['fig_h'] = bottom
        return out
    if layout == MAIN:
        wm = 11.2
        ws = width_cm - left - right - wm - gap
        hm = wm * ratio
        if hm > 13.0:
            hm = 13.0
            wm = hm / ratio
            ws = min(width_cm - left - right - wm - gap, 6.0)
        hs = ws * ratio
        if 2 * hs + title_h + gap > hm:
            hs = (hm - title_h - gap) / 2
            ws = hs / ratio
        xr = left + wm + gap
        out['maps'] = [(left, title_h, wm, hm), (xr, title_h, ws, hs), (xr, title_h + hs + title_h + gap, ws, hs)]
        top = title_h + max(hm, 2 * hs + title_h + gap) + ticks
        # below: the colour bar (vertical) and legend under the main map, the locator under the small maps
        lw = ws
        lh = lw * loc_ratio if use_loc else 0.0
        strip = max(3.6, lh)
        out['loc'] = (xr, top, lw, lh) if use_loc else None
        out['cbar'] = (left, top, CB_W, strip - 0.2)
        out['legend'] = (left + CB_W + CB_LABEL + 0.4, top)
        out['fig_h'] = top + strip + 0.2
        return out
    if layout == STACK:
        col_w = 4.4
        pw = width_cm - left - right - gap - col_w
        ph = pw * ratio
        if ph > 7.5:
            ph, pw = 7.5, 7.5 / ratio
        out['maps'] = [(left, title_h + i * (ph + title_h + 0.25), pw, ph) for i in range(3)]
        maps_bottom = title_h + 3 * ph + 2 * (title_h + 0.25) + ticks
        xr = left + pw + gap
        col_w = width_cm - right - xr
        y = title_h
        if use_loc:
            lh = col_w * loc_ratio
            out['loc'] = (xr, y, col_w, lh)
            y += lh + 0.7
        else:
            out['loc'] = None
        cb_h = min(ph, 6.5)
        out['cbar'] = (xr, y, CB_W, cb_h)
        out['legend'] = (xr, y + cb_h + 0.5)
        out['fig_h'] = max(maps_bottom, y + cb_h + 0.5 + 0.45 * has_legend_rows + 0.3)
        return out
    # ROW: main, low, high from left to right, the colour bar at the right end
    pw = (width_cm - left - right - 2 * gap - (0.35 + CB_W + CB_LABEL)) / 3
    ph = pw * ratio
    out['maps'] = [(left + i * (pw + gap), title_h, pw, ph) for i in range(3)]
    out['cbar'] = (left + 3 * pw + 2 * gap + 0.35, title_h, CB_W, ph)
    top = title_h + ph + ticks
    if use_loc:
        lw = min(3.8, 2.8 / loc_ratio)
        lh = lw * loc_ratio
        out['loc'] = (width_cm - right - lw, top, lw, lh)
    else:
        out['loc'] = None
        lh = 0.0
    out['legend'] = (left, top)
    out['fig_h'] = top + max(lh, 0.45 * has_legend_rows + 0.3) + 0.2
    return out


def drawdown_figure(main, frame, X, Y, levels, low=None, high=None, titles=('Input T and S', 'Low', 'High'),
                    dd_unit='m', dd_factor=1.0, cmap_name='YlOrRd', basemap=None, bores=(), lines=(), towns=None,
                    polys=(), alpha=0.65, layout=MAIN, locator='Country', scale_corner='Bottom right',
                    north_corner='Top right', labels=False, credit='', contour_labels=True, width_cm=18.0,
                    marker_size=12, letters=None, letters_pos=None, locator_bounds=None):
    # locator_bounds: (west, east, south, north) in degrees for the locator map when it is set by hand
    # main: the map for the input T and S (2D, metres); low and high: the percentile maps, or None.
    # The main map comes first in every layout. Returns the figure; fig._panels holds the map axes
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    geo = frame.geographic
    A, B = frame.to_lonlat(X, Y) if geo else frame.from_calc(X, Y)
    extent = plot_extent(frame, X, Y)
    w, e, s, nn = extent
    k = _km_per_deg_lon(0.5 * (s + nn)) / 110.57 if geo else 1.0
    ratio = (nn - s) / ((e - w) * k)
    dark = basemap is not None
    fg, bg = ('white', 'black') if dark else ('black', 'white')
    uncertain = low is not None and high is not None
    use_locator = geo and locator in ('Country', 'State or province', 'Set by hand')
    region = None
    if use_locator:
        region = locator_region(extent, locator, locator_bounds if locator == 'Set by hand' else None)

    fields = [main] + ([low, high] if uncertain else [])
    lv = [v * dd_factor for v in levels]
    finite = [np.nanmin(f) for f in fields if np.isfinite(f).any()]
    has_neg = bool(finite) and min(finite) < -lv[0]
    bounds, cmap, norm = colour_norm(lv, cmap_name, negative=has_neg)
    style = dict(basemap=basemap, bounds=bounds, cmap=cmap, norm=norm, has_neg=has_neg, alpha=alpha,
                 line_col='white' if dark else '0.15', fg=fg, bg=bg, contour_labels=contour_labels,
                 dd_factor=dd_factor, lines=list(lines), polys=list(polys), bores=list(bores), towns=towns,
                 labels=labels, marker_size=marker_size, scale_corner=scale_corner, north_corner=north_corner)

    handles = [Line2D([], [], ls='', marker='o', mfc='black', mec='0.6', mew=0.6, ms=4, label='Pumping bore')]
    for kind in sorted({ln.kind for ln in lines}):
        handles.append(Line2D([], [], color=plots.BOUNDARY_STYLE[kind]['color'], lw=2.0, label=f'{kind} boundary'))
    if towns is not None and len(towns) and geo:
        handles.append(Line2D([], [], ls='', marker='s', mfc='black', mec='0.6', mew=0.6, ms=3.5, label='Town'))
    for layer in polys:
        if layer['gdf'].geom_type.str.contains('Line').all():
            handles.append(Line2D([], [], color=layer['edge'], lw=layer['width'], label=layer['label']))
        else:
            handles.append(Patch(facecolor=mcolors.to_rgba(layer['face'], layer['alpha']), edgecolor=layer['edge'],
                                 linewidth=layer['width'], label=layer['label']))
    if use_locator:
        handles.append(Patch(facecolor='none', edgecolor=LOCATOR_RED, linewidth=1.0, label='Map extent'))

    lay = _layout(layout, uncertain, ratio, _locator_ratio(region) if use_locator else None, width_cm, len(handles))
    credit_h = 0.55 if credit else 0.0
    fig_h = lay['fig_h'] + credit_h
    fig = Figure(figsize=(width_cm * CM, fig_h * CM), dpi=150)
    FigureCanvasAgg(fig)

    def rect(box):
        x, y, bw, bh = box
        return [x / width_cm, 1 - (y + bh) / fig_h, bw / width_cm, bh / fig_h]

    axes = []
    with matplotlib.rc_context(plots.STYLE):
        for i, F in enumerate(fields):
            box = lay['maps'][i]
            ax = fig.add_axes(rect(box))
            small = lay['small'][i]
            if layout == ROW and uncertain:
                ylab, xlab = i == 0, True
            elif layout == STACK and uncertain:
                ylab, xlab = True, i == 2
            else:
                ylab, xlab = not small, True
            _panel(ax, F, A, B, extent, frame, X, Y, style, small=small, first=(i == 0), ylabels=ylab, xlabels=xlab)
            ax.set_title(titles[i], loc='center', fontsize=7 if small else 8, pad=3)
            axes.append(ax)
        if use_locator and lay['loc'] is not None:
            draw_locator(fig.add_axes(rect(lay['loc'])), extent, region)
        cax = fig.add_axes(rect(lay['cbar']))
        sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap)
        if has_neg:
            cb = fig.colorbar(sm, cax=cax, orientation='vertical', extend='both')
        else:
            top = bounds[-1] + (bounds[-1] - bounds[-2] if len(bounds) > 1 else bounds[-1])
            cb = fig.colorbar(sm, cax=cax, orientation='vertical', boundaries=bounds + [top], values=bounds,
                              spacing='uniform')
        cb.set_ticks(bounds)
        cb.set_ticklabels([f'{v / dd_factor:g}' for v in bounds])
        cb.ax.tick_params(labelsize=7)
        cb.set_label(f'Drawdown ({dd_unit})' + ('\nnegative is a rise' if has_neg else ''), fontsize=8)
        lx, ly = lay['legend']
        fig.legend(handles=handles, loc='upper left', bbox_to_anchor=(lx / width_cm, 1 - ly / fig_h), ncols=1,
                   fontsize=7, borderaxespad=0, handlelength=1.6, labelspacing=0.5)
        if credit:
            import textwrap
            half = max(40, len(credit) // 2 + 10)
            fig.text(1.5 / width_cm, 0.1 / fig_h, textwrap.fill(credit, half), ha='left', va='bottom', fontsize=5,
                     color='0.45', linespacing=1.3)
        if len(axes) > 1:
            plots.panel_letters(axes, letters, letters_pos or plots.PANEL_LABEL_POS[0])
    fig._panels = axes
    return fig
