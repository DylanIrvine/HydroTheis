# reading uploaded tables: bores (and a schedule in the same file, as in Year_N columns), and
# pumping schedules

import io
import re

import pandas as pd

from . import schedule

_NAME = ('name', 'bore', 'borename', 'boreid', 'id', 'well', 'site', 'rn', 'registrationnumber')
_X = ('x', 'easting', 'east', 'e', 'mgaeasting', 'utmeasting', 'lon', 'long', 'longitude', 'londd', 'longitudedd')
_Y = ('y', 'northing', 'north', 'n', 'mganorthing', 'utmnorthing', 'lat', 'latitude', 'latdd', 'latitudedd')
_RATE = ('rate', 'q', 'pumpingrate')


class InputError(ValueError):
    pass


def _key(c):
    return re.sub(r'[\s_()\[\]]+', '', str(c)).lower()


def read_table(data, name):
    # a CSV or the first sheet of an xlsx
    if str(name).lower().endswith(('.xlsx', '.xls')):
        table = pd.read_excel(io.BytesIO(data))
    else:
        table = pd.read_csv(io.BytesIO(data))
    table.columns = [str(c).strip() for c in table.columns]
    return table


def bores_from_table(table):
    # (bores table with Name, X, Y, and Rate if given; schedule table or None; whether the schedule
    # times are in years; notes)
    cols = {_key(c): c for c in table.columns}
    xcol = next((cols[k] for k in _X if k in cols), None)
    ycol = next((cols[k] for k in _Y if k in cols), None)
    if xcol is None or ycol is None:
        raise InputError('The bore file needs coordinate columns: x and y, Easting and Northing, or Lon and Lat.')
    ncol = next((cols[k] for k in _NAME if k in cols), None)
    notes = []
    out = pd.DataFrame({'X': pd.to_numeric(table[xcol], errors='coerce'),
                        'Y': pd.to_numeric(table[ycol], errors='coerce')})
    if ncol is None:
        out.insert(0, 'Name', [f'Bore {i + 1}' for i in range(len(table))])
        notes.append('There is no name column, so the bores are numbered in order.')
    else:
        out.insert(0, 'Name', table[ncol].astype(str).str.strip())
    rcol = next((cols[k] for k in _RATE if k in cols), None)
    if rcol is not None:
        out['Rate'] = pd.to_numeric(table[rcol], errors='coerce')
    bad = out['X'].isna() | out['Y'].isna()
    if bad.any():
        notes.append(f'{int(bad.sum())} row(s) without both coordinates were left out.')
    keep = ~bad
    out = out[keep].reset_index(drop=True)
    if out.empty:
        raise InputError('No rows in the bore file have both coordinates.')
    if out['Name'].duplicated().any():
        dup = out['Name'][out['Name'].duplicated()].unique()
        raise InputError('Bore names must be different. Repeated: ' + ', '.join(map(str, dup[:8])) + '.')
    # a schedule in the same file (one column per year or per time)
    sched, in_years = None, False
    named = table[keep].reset_index(drop=True).copy()
    named['__name'] = out['Name']
    wide = named[['__name'] + [c for c in table.columns if c not in (xcol, ycol, ncol, rcol)]]
    long, in_years = schedule.wide_to_long(wide, '__name')
    if long is not None and len(long):
        sched = long
        notes.append(f'The file also holds a pumping schedule ({len(long)} rate entries), which has been loaded'
                     + (' (Year_N columns: year N starts at N - 1 years).' if in_years else '.'))
    return out, sched, in_years, notes


def schedule_from_table(table):
    # a long schedule (Bore, Start time, Rate), or a wide one (Bore, then one column per start time)
    cols = {_key(c): c for c in table.columns}
    if any(k in cols for k in ('starttime', 'start', 'time', 't')) and any(k in cols for k in ('rate', 'q')):
        b = next((cols[k] for k in _NAME if k in cols), None)
        t = next(cols[k] for k in ('starttime', 'start', 'time', 't') if k in cols)
        q = next(cols[k] for k in ('rate', 'q') if k in cols)
        if b is None:
            raise InputError('The schedule needs a Bore column.')
        out = pd.DataFrame({'Bore': table[b].astype(str).str.strip(),
                            'Start time': pd.to_numeric(table[t], errors='coerce'),
                            'Rate': pd.to_numeric(table[q], errors='coerce')})
        return out.dropna().reset_index(drop=True), False
    b = next((cols[k] for k in _NAME if k in cols), table.columns[0])
    long, in_years = schedule.wide_to_long(table, b)
    if long is None:
        raise InputError('The schedule needs the columns Bore, Start time and Rate, or one row per bore with a '
                         'column for each start time.')
    return long, in_years


def points_from_table(table):
    cols = {_key(c): c for c in table.columns}
    xcol = next((cols[k] for k in _X if k in cols), None)
    ycol = next((cols[k] for k in _Y if k in cols), None)
    if xcol is None or ycol is None:
        raise InputError('The file needs coordinate columns.')
    ncol = next((cols[k] for k in _NAME if k in cols), None)
    out = pd.DataFrame({'Name': table[ncol].astype(str) if ncol else [f'Point {i + 1}' for i in range(len(table))],
                        'X': pd.to_numeric(table[xcol], errors='coerce'),
                        'Y': pd.to_numeric(table[ycol], errors='coerce')})
    return out.dropna().reset_index(drop=True)
