# coordinate systems. Every calculation is done in metres on a flat grid ("calculation
# coordinates"). Inputs can be decimal degrees, a projected system in metres, or local x and y
#
# decimal degrees are treated as WGS84. GDA94 and GDA2020 latitudes and longitudes differ from
# WGS84 by less than 2 m, which does not matter at the scale of a drawdown map

import math

import numpy as np

DEGREES = 'Decimal degrees (longitude and latitude)'
PROJECTED = 'Projected coordinates (eastings and northings in metres)'
LOCAL = 'Local x and y (no map background)'
MODES = [DEGREES, PROJECTED, LOCAL]

# projected systems offered by name. Zone-based systems need a zone (and a hemisphere for UTM)
AUTO_UTM = 'UTM, WGS84 (zone chosen from the bores)'
SYSTEMS = {
    'UTM, WGS84': dict(zones=range(1, 61), hemisphere=True,
                       epsg=lambda z, south: (32700 if south else 32600) + z),
    'MGA, GDA2020 (Australia)': dict(zones=range(46, 60), hemisphere=False, epsg=lambda z, south: 7800 + z),
    'MGA, GDA94 (Australia)': dict(zones=range(48, 59), hemisphere=False, epsg=lambda z, south: 28300 + z),
    'UTM, NAD83 (North America)': dict(zones=range(1, 24), hemisphere=False, epsg=lambda z, south: 26900 + z),
    'UTM, ETRS89 (Europe)': dict(zones=range(28, 39), hemisphere=False, epsg=lambda z, south: 25800 + z),
    'British National Grid (EPSG:27700)': dict(zones=None, epsg=lambda z, south: 27700),
    'New Zealand Transverse Mercator (EPSG:2193)': dict(zones=None, epsg=lambda z, south: 2193),
    'Other (enter an EPSG code)': dict(zones=None, epsg=None),
}


class CRSError(ValueError):
    pass


def utm_zone(lon, lat):
    # (zone, south) for a longitude and latitude
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) % 60 + 1
    return zone, float(lat) < 0


def utm_epsg(lon, lat):
    zone, south = utm_zone(lon, lat)
    return (32700 if south else 32600) + zone


def check_metric(epsg):
    # the CRS for an EPSG code, if it is a projected system in metres. Raises CRSError otherwise
    from pyproj import CRS
    try:
        crs = CRS.from_epsg(int(epsg))
    except Exception:
        raise CRSError(f'EPSG:{epsg} is not a known coordinate reference system.')
    if not crs.is_projected:
        raise CRSError(f'EPSG:{epsg} ({crs.name}) is not a projected system. Choose decimal degrees for '
                       'latitude and longitude.')
    unit = crs.axis_info[0].unit_name if crs.axis_info else ''
    if unit not in ('metre', 'meter'):
        raise CRSError(f'EPSG:{epsg} ({crs.name}) is in {unit or "an unknown unit"}, not metres. Choose a system '
                       'in metres.')
    return crs


def crs_name(epsg):
    from pyproj import CRS
    try:
        return CRS.from_epsg(int(epsg)).name
    except Exception:
        return f'EPSG:{epsg}'


class Frame:
    # converts between what the user typed (input coordinates), the calculation grid (metres)
    # and longitude and latitude (for the map background)
    #
    # mode: DEGREES, PROJECTED or LOCAL
    # epsg: the projected system (PROJECTED), or the calculation system (DEGREES, chosen from the bores)
    # length_factor: metres per input unit (LOCAL only)

    def __init__(self, mode, epsg=None, length_factor=1.0):
        self.mode = mode
        self.epsg = None if epsg is None else int(epsg)
        self.length_factor = float(length_factor)
        self._fwd = self._inv = None
        if mode in (DEGREES, PROJECTED):
            if self.epsg is None:
                raise CRSError('A coordinate system is needed.')
            check_metric(self.epsg)
            from pyproj import Transformer
            self._fwd = Transformer.from_crs(4326, self.epsg, always_xy=True)   # lon, lat -> x, y
            self._inv = Transformer.from_crs(self.epsg, 4326, always_xy=True)

    @property
    def geographic(self):
        # True if the results can be placed on the Earth (map background, GeoTIFF with a CRS)
        return self.mode in (DEGREES, PROJECTED)

    def to_calc(self, a, b):
        # input coordinates -> calculation metres
        a = np.asarray(a, dtype=float)
        b = np.asarray(b, dtype=float)
        if self.mode == DEGREES:
            x, y = self._fwd.transform(a, b)
            return np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        if self.mode == PROJECTED:
            return a.copy(), b.copy()
        return a * self.length_factor, b * self.length_factor

    def from_calc(self, x, y):
        # calculation metres -> input coordinates
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.mode == DEGREES:
            a, b = self._inv.transform(x, y)
            return np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        if self.mode == PROJECTED:
            return x.copy(), y.copy()
        return x / self.length_factor, y / self.length_factor

    def to_lonlat(self, x, y):
        # calculation metres -> longitude, latitude (geographic frames only)
        if not self.geographic:
            raise CRSError('Local coordinates have no longitude and latitude.')
        lon, lat = self._inv.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)

    def describe(self):
        if self.mode == LOCAL:
            return f'Local x and y (1 unit = {self.length_factor:g} m)'
        name = crs_name(self.epsg)
        if self.mode == DEGREES:
            return f'Decimal degrees (WGS84), calculated in EPSG:{self.epsg} ({name})'
        return f'EPSG:{self.epsg} ({name})'


def check_degrees(lon, lat):
    # notes on longitude and latitude columns that do not look like decimal degrees
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    notes = []
    if np.any(np.abs(lat) > 90) or np.any(np.abs(lon) > 180):
        msg = 'Some coordinates are not decimal degrees (latitude beyond 90 or longitude beyond 180).'
        if np.nanmax(np.abs(np.r_[lon, lat])) > 1000:
            msg += ' They look like eastings and northings: choose projected coordinates instead.'
        notes.append(msg)
    return notes


def zone_spread_note(lon):
    # a warning when the points cover more than one UTM zone width, where distances start to stretch
    lon = np.asarray(lon, dtype=float)
    if lon.size and np.nanmax(lon) - np.nanmin(lon) > 6.0:
        return ('The bores and points span more than 6 degrees of longitude, wider than one UTM zone. '
                'Distances near the edges are stretched by up to about 0.1%, more further out.')
    return None
