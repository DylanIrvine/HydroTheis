# pumping schedules. Each bore's pumping is a step function: a rate that holds from a start
# time until the next change. The Theis solution is linear, so each change in rate is a new
# bore switched on at that time with the change in rate (superposition)
#
# internally: times in days from the start of the calculation, rates in m³/d.
# A positive rate is pumping (extraction), a negative rate is injection

import re

import numpy as np
import pandas as pd

from . import units

MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
MONTH_DAYS = units.DAYS_PER_YEAR / 12.0     # every month the same length

# column names recognised in uploads (lower case, spaces and underscores removed)
_NAME = ('bore', 'name', 'borename', 'boreid', 'id', 'well', 'site')
_TIME = ('time', 'start', 'starttime', 't', 'from')
_RATE = ('rate', 'q', 'pumpingrate', 'pumping', 'extraction')


class ScheduleError(ValueError):
    pass


def _key(c):
    return re.sub(r'[\s_]+', '', str(c)).lower()


def stages_from_steps(times, rates):
    # (start times, changes in rate) from a step function given as start times and rates.
    # The rate before the first time is zero. Repeated times: the last one wins
    t = np.asarray(times, dtype=float)
    q = np.asarray(rates, dtype=float)
    keep = np.isfinite(t) & np.isfinite(q)
    t, q = t[keep], q[keep]
    if t.size == 0:
        return np.zeros(0), np.zeros(0)
    order = np.argsort(t, kind='stable')
    t, q = t[order], q[order]
    last = np.r_[t[1:] != t[:-1], True]
    t, q = t[last], q[last]
    dq = np.diff(np.r_[0.0, q])
    nz = dq != 0
    return t[nz], dq[nz]


def rate_at(t_on, dq, t):
    # the pumping rate at times t, from the stages
    t = np.asarray(t, dtype=float)
    out = np.zeros_like(t)
    for tk, d in zip(t_on, dq):
        out += np.where(t >= tk, d, 0.0)
    return out


def from_table(table, bore_names, time_factor, rate_factor):
    # stages for each bore from a long table (Bore, Start time, Rate) in the chosen units.
    # returns {bore: (t_on in days, dq in m³/d)}, and notes for the user
    cols = {_key(c): c for c in table.columns}
    bcol = next((cols[k] for k in _NAME if k in cols), None)
    tcol = next((cols[k] for k in _TIME if k in cols), None)
    qcol = next((cols[k] for k in _RATE if k in cols), None)
    if bcol is None or tcol is None or qcol is None:
        raise ScheduleError('The schedule needs the columns Bore, Start time and Rate.')
    t = pd.to_numeric(table[tcol], errors='coerce')
    q = pd.to_numeric(table[qcol], errors='coerce')
    names = table[bcol].astype(str).str.strip()
    notes = []
    bad = t.isna() | q.isna() | table[bcol].isna()
    if bad.any():
        notes.append(f'{int(bad.sum())} schedule row(s) with a blank bore, time or rate were left out.')
    if (t[~bad] < 0).any():
        raise ScheduleError('Start times must be zero or more (time is counted from the start of the calculation).')
    unknown = sorted(set(names[~bad]) - set(bore_names))
    if unknown:
        notes.append('Schedule rows for bores that are not in the bore table were left out: '
                     + ', '.join(unknown[:8]) + (' ...' if len(unknown) > 8 else '') + '.')
    out = {}
    for b in bore_names:
        m = (~bad) & (names == b)
        out[b] = stages_from_steps(t[m].to_numpy() * time_factor, q[m].to_numpy() * rate_factor)
    silent = [b for b, (tt, _) in out.items() if tt.size == 0]
    if silent:
        notes.append('No pumping is set for: ' + ', '.join(silent[:8]) + (' ...' if len(silent) > 8 else '') +
                     '. These bores are shown but do not pump.')
    return out, notes


def seasonal(bore_rates, months, years, rate_factor):
    # the same months every year, for a number of years, then off.
    # bore_rates: {bore: rate in the chosen unit}. months: 1 to 12. The calculation starts on 1 January,
    # and every month is one twelfth of a year (30.44 days)
    on = np.zeros(int(years) * 12 + 1, dtype=bool)
    for k in range(int(years) * 12):
        on[k] = (k % 12) + 1 in months
    change = np.nonzero(np.diff(np.r_[False, on]))[0]
    t = change * MONTH_DAYS
    level = on[change].astype(float)
    return {b: stages_from_steps(t, level * float(r) * rate_factor) for b, r in bore_rates.items()}


def wide_to_long(table, name_col, time_factor_years_to_unit=None):
    # a wide table (one row per bore, one column per start time) to the long form.
    # Columns named like Year_1_ML_per_year are the start of that year (Year_1 starts at 0).
    # Other columns whose name is a number are that start time, in the chosen time unit.
    # returns (long table with Bore, Start time, Rate, whether the times are in years)
    rows = []
    year_cols, num_cols = {}, {}
    for c in table.columns:
        if c == name_col:
            continue
        m = re.match(r'^\s*year[\s_]*(\d+)', str(c), re.IGNORECASE)
        if m:
            year_cols[c] = int(m.group(1)) - 1
            continue
        try:
            num_cols[c] = float(str(c).strip())
        except ValueError:
            pass
    if year_cols and num_cols:
        raise ScheduleError('Use either Year_N columns or numbered time columns, not both.')
    use, in_years = (year_cols, True) if year_cols else (num_cols, False)
    if not use:
        return None, False
    for _, row in table.iterrows():
        for c, t in use.items():
            q = pd.to_numeric(row[c], errors='coerce')
            if pd.notna(q):
                rows.append({'Bore': str(row[name_col]).strip(), 'Start time': t, 'Rate': float(q)})
    return pd.DataFrame(rows, columns=['Bore', 'Start time', 'Rate']), in_years


def template(bore_names, time_unit, rate_unit):
    # an example long table: each bore pumps from time 0, the first stops part way
    rows = []
    for i, b in enumerate(bore_names[:20]):
        rows.append({'Bore': b, 'Start time': 0, 'Rate': 10})
    if bore_names:
        rows.append({'Bore': bore_names[0], 'Start time': 5 if time_unit == 'years' else 1000, 'Rate': 0})
    text = (f'Start times are in {time_unit} from the start of the calculation and rates in {rate_unit}. '
            'Each rate holds until the next row for that bore. A rate of 0 switches the bore off.')
    return pd.DataFrame(rows), text


def stage_table(stages, time_factor, rate_factor, time_unit, rate_unit):
    # the step function for each bore, for the workbook, in the chosen units
    rows = []
    for b, (t_on, dq) in stages.items():
        q = np.cumsum(dq)
        for tk, qk in zip(t_on, q):
            rows.append({'Bore': b, f'Start time ({time_unit})': tk / time_factor,
                         f'Rate from this time ({rate_unit})': qk / rate_factor})
    return pd.DataFrame(rows)


def last_change(stages):
    t = [float(tt.max()) for tt, _ in stages.values() if tt.size]
    return max(t) if t else 0.0
