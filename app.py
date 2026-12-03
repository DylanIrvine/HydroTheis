# HydroTHEIS
# drawdown from pumping bores (Theis 1935), with superposition, straight boundaries and
# uncertainty in transmissivity and storativity.
# Run with: streamlit run app.py

import datetime as dt
import io
import math
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from hydrotheis import VERSION as APP_VERSION
from hydrotheis import boundaries, coords, engine, inputs, maps, outputs, plots, run_counter, schedule, units
from hydrotheis import uncertainty as U

# %% page setup

APP_NAME = 'HydroTHEIS'
APP_URL = 'https://hydrotheis.streamlit.app/'
LOGO = 'logo/HydroTHEIS_logo.png'
FAVICON = 'logo/HydroTHEIS_icon.png'
YR = units.DAYS_PER_YEAR
MAX_POINTS = 3
MAX_SECTION_TIMES = 6

st.set_page_config(page_title=APP_NAME, page_icon=FAVICON)
ss = st.session_state

# %% header

head_text, head_logo = st.columns([3, 1], vertical_alignment='center')
with head_text:
    st.title(APP_NAME)
    st.subheader('Drawdown from pumping bores, with uncertainty in T and S')
    st.write('Dylan Irvine, Charles Darwin University.')
    st.caption(f'Version {APP_VERSION}')
with head_logo:
    try:
        st.image(LOGO, width='stretch')
    except Exception:
        pass

st.markdown(
    'HydroTHEIS calculates the drawdown caused by one or more pumping bores with the Theis (1935) '
    'solution. Each bore can have its own pumping schedule, and the effects of every bore and every '
    'change in rate are added together. Transmissivity and storativity can be given as ranges: the '
    'app draws many pairs of values and reports the drawdown at chosen percentiles, as time series at '
    'points, cross sections and maps. Straight no-flow or constant-head boundaries can be added.\n\n'
    'The Theis solution assumes a uniform aquifer of infinite extent (apart from the boundaries you '
    'add). It suits screening, teaching and first estimates; it does not replace a site-specific model.')

if 'run_count' not in ss:
    ss['run_count'] = run_counter.get_runs()
if ss['run_count'] is not None:
    st.caption(f"This tool has been run {ss['run_count']:,} times.")

with st.expander('**Privacy and data handling**'):
    st.markdown(
        '**Your data**\n'
        '- Everything you enter or upload is held in memory on the server for your session and '
        'discarded when it ends. Nothing is saved to a database or to permanent storage.\n'
        '- The results exist only in the files you download.\n'
        '- With satellite imagery chosen, the map extent (not your data) is sent to Esri to fetch the '
        'imagery tiles.\n\n'
        '**You**\n'
        '- No login, and no record kept by this app of who you are or where you are.\n'
        '- The only thing recorded is a single running total: the number of completed runs.\n\n'
        '**What this does not cover**\n'
        '- Processing happens on the server that hosts the app. On the public web version your inputs '
        'travel to that host (which may be outside Australia). The hosting provider and the Streamlit '
        'framework may keep their own logs under their own privacy policies.\n'
        '- If your data are confidential, contact the author about running the app on your own machine.')

with st.expander('**Background: the method and its assumptions**'):
    st.markdown('**The Theis solution.** A bore pumping at a constant rate $Q$ from a confined aquifer of '
                'transmissivity $T$ and storage coefficient $S$ causes a drawdown $s$ at distance $r$ after '
                'time $t$ of')
    st.latex(r's = \frac{Q}{4 \pi T} W(u), \qquad u = \frac{r^2 S}{4 T t}, \qquad '
             r'W(u) = \int_u^\infty \frac{e^{-y}}{y}\, dy')
    st.markdown(
        '$W(u)$ is the well function (the exponential integral $E_1$). For an unconfined aquifer, $S$ '
        'is the specific yield.\n\n'
        '**Superposition.** The solution is linear in $Q$. A change in rate at time $t_k$ is treated as '
        'a new bore switched on at $t_k$ with the change in rate $\\Delta Q_k$, and the drawdown from '
        'every bore is added:')
    st.latex(r's(x, y, t) = \sum_{\text{bores}} \sum_{k:\, t_k < t} \frac{\Delta Q_k}{4 \pi T} '
             r'W\!\left(\frac{r^2 S}{4 T (t - t_k)}\right)')
    st.markdown(
        'A negative rate is injection, which raises the water level (a negative drawdown).\n\n'
        '**Boundaries.** A straight no-flow boundary is represented by an image bore mirrored across '
        'the line, with the same schedule; a constant-head boundary (for example a fully penetrating '
        'stream that holds its level) by an image with the opposite sign (Ferris et al. 1962). With two '
        'lines the images are reflected again, which gives an exact answer when the lines are parallel '
        'or enclose the bores in a wedge of 180/n degrees (90, 60, 45 ...). Results beyond a boundary '
        'are left blank. The lines are treated as infinitely long.\n\n'
        '**Unconfined aquifers (optional).** The Theis solution does not allow for the aquifer getting '
        'thinner as it is drawn down. The Jacob (1944) correction converts the calculated drawdown $s$ '
        "to the drawdown in an unconfined aquifer of saturated thickness $b$, $s'$:")
    st.latex(r"s = s' - \frac{s'^2}{2b} \quad \Rightarrow \quad s' = b \left(1 - \sqrt{1 - \frac{2s}{b}}\right)")
    st.markdown(
        "Where $s \\geq b/2$ there is no solution: the aquifer is dewatered there, $s'$ is set to $b$ "
        'and the app says so. The correction is reasonable while drawdown is a modest fraction of $b$; '
        'it does not account for delayed yield.\n\n'
        '**Uncertainty.** $T$ and $S$ are each given a median and a low and high value at chosen '
        'percentiles (or a factor either side of the median). Each is log-normal on either side of its '
        'median, with the spread on each side set so that the low and high values fall at those '
        'percentiles, so an uneven range is kept as given. Pairs of values are drawn by Latin hypercube '
        'sampling (McKay et al. 1979), independently by default, or with a chosen correlation between '
        '$\\ln T$ and $\\ln S$. Every output is calculated for every pair, and the chosen percentiles '
        'are taken separately at each point, time and map cell.\n\n'
        '**Reading the percentile maps.** The low and high maps are not maps for one low or one high '
        'pair of $T$ and $S$. Higher $T$ gives less drawdown near a bore but more drawdown further away, '
        'so no single pair gives the lowest or highest drawdown everywhere. Each cell instead shows the '
        'drawdown that the chosen share of samples falls below at that cell. For example, outside the '
        '1 m contour of the 95th percentile map, fewer than 5% of samples give 1 m or more. The middle '
        'map uses the input (median) $T$ and $S$ by default; the 50th percentile of the samples can be '
        'chosen instead, and differs a little because both values vary.\n\n'
        '**Numerical method.** $W(u)$ is taken from a table built from the exact exponential integral '
        '(agreement better than 5 parts in a million). Time series are calculated directly at each '
        'point. For maps and cross sections, the drawdown from each bore is calculated on a fine set of '
        'distances and interpolated onto the cells, which agrees with the direct calculation to about '
        '0.1% of the largest drawdown. Distances closer to a bore than its radius use the radius.\n\n'
        '**Assumptions**\n'
        '- The aquifer is uniform, the same in all directions, of constant thickness, and (apart from '
        'the boundaries you add) infinitely wide.\n'
        '- Flow to the bores is horizontal; bores fully penetrate the aquifer; there is no leakage from '
        'other layers, recharge or change in evapotranspiration caused by pumping.\n'
        '- Drawdown is the change caused by the pumping only. Add it to the water level you would '
        'expect without pumping.\n'
        '- Drawdown in a pumping bore itself also depends on well losses, which are not included.')

with st.expander('**How to cite and references**'):
    st.write(
        'This app:\n\n'
        f'Irvine, D.J. ({dt.date.today().year}). {APP_NAME} (version {APP_VERSION}) [Web application]. '
        f'Charles Darwin University. {APP_URL}\n\n'
        'References:\n\n'
        'Ferris, J.G., Knowles, D.B., Brown, R.H., and Stallman, R.W. (1962). Theory of aquifer tests. '
        'U.S. Geological Survey Water-Supply Paper 1536-E.\n\n'
        'Jacob, C.E. (1944). Notes on determining permeability by pumping tests under water-table '
        'conditions. U.S. Geological Survey open-file report (mimeographed).\n\n'
        'Kruseman, G.P., and de Ridder, N.A. (1994). Analysis and evaluation of pumping test data '
        '(2nd edition). Publication 47, International Institute for Land Reclamation and Improvement, '
        'Wageningen.\n\n'
        'McKay, M.D., Beckman, R.J., and Conover, W.J. (1979). A comparison of three methods for '
        'selecting values of input variables in the analysis of output from a computer code. '
        'Technometrics 21(2), 239-245.\n\n'
        'Theis, C.V. (1935). The relation between the lowering of the piezometric surface and the rate '
        'and duration of discharge of a well using ground-water storage. Eos, Transactions American '
        'Geophysical Union 16(2), 519-524.')


def problem(msg):
    ss.setdefault('_problems', []).append(msg)


ss['_problems'] = []

# %% 1. coordinates

st.header('1. Coordinates')
mode = st.radio('Coordinates of the bores and points', coords.MODES, horizontal=False, key='coord_mode')
epsg = None
length_unit, length_factor = 'm', 1.0
if mode == coords.PROJECTED:
    c1, c2, c3 = st.columns([2, 1, 1])
    system = c1.selectbox('Coordinate system', list(coords.SYSTEMS), key='crs_system')
    info = coords.SYSTEMS[system]
    if info['epsg'] is None:
        epsg = c2.number_input('EPSG code', min_value=1024, max_value=999999, value=7853, step=1, key='crs_epsg')
    elif info.get('zones') is not None:
        zones = list(info['zones'])
        default_zone = 53 if 53 in zones else zones[len(zones) // 2]
        zone = c2.selectbox('Zone', zones, index=zones.index(default_zone), key=f'crs_zone_{system}')
        south = True
        if info.get('hemisphere'):
            south = c3.radio('Hemisphere', ['South', 'North'], key='crs_hemi') == 'South'
        epsg = info['epsg'](zone, south)
    else:
        epsg = info['epsg'](None, None)
    try:
        crs = coords.check_metric(epsg)
        st.caption(f'EPSG:{epsg}: {crs.name}. Distances are calculated in this system.')
    except coords.CRSError as exc:
        st.error(str(exc))
        problem('Choose a projected coordinate system in metres.')
        epsg = None
elif mode == coords.DEGREES:
    st.caption('Longitude and latitude in decimal degrees (WGS84; GDA94 and GDA2020 differ by less than '
               '2 m). The calculation uses the UTM zone at the centre of the bores, given below the bore table.')
else:
    c1, _ = st.columns([1, 3])
    length_unit = c1.selectbox('Unit of x and y', list(units.LENGTH), key='local_unit')
    length_factor = units.LENGTH[length_unit]
    st.caption('Local coordinates have no position on the Earth, so the maps have no background and the '
               'GeoTIFFs have no coordinate system.')

if mode == coords.DEGREES:
    XLAB, YLAB = 'Longitude', 'Latitude'
elif mode == coords.PROJECTED:
    XLAB, YLAB = 'Easting (m)', 'Northing (m)'
else:
    XLAB, YLAB = f'x ({length_unit})', f'y ({length_unit})'

# %% 2. bores

st.header('2. Pumping bores')
st.caption('Add a row for each bore, or upload a CSV or Excel file with a name and the two coordinates '
           '(x and y, Easting and Northing, or Lon and Lat). A file with Year_1, Year_2 ... columns (as in '
           'a bore-by-bore pumping table) also loads the schedule.')

DEFAULT_BORES = {
    coords.DEGREES: pd.DataFrame({'Name': ['PB1', 'PB2', 'PB3'], 'X': [134.300, 134.320, 134.312],
                                  'Y': [-20.880, -20.872, -20.898]}),
    coords.PROJECTED: pd.DataFrame({'Name': ['PB1', 'PB2', 'PB3'], 'X': [426500.0, 428600.0, 427750.0],
                                    'Y': [7690800.0, 7691700.0, 7688800.0]}),
    coords.LOCAL: pd.DataFrame({'Name': ['PB1', 'PB2', 'PB3'], 'X': [0.0, 2000.0, 1200.0],
                                'Y': [0.0, 900.0, -2000.0]}),
}
ss.setdefault('bores_n', 0)
if ss.get('bores_mode') != mode:
    ss['bores_src'] = DEFAULT_BORES[mode].copy()
    ss['bores_mode'] = mode
    ss['bores_n'] += 1

c1, c2 = st.columns(2)
with c1:
    up = st.file_uploader('Upload bores (CSV or Excel)', type=['csv', 'xlsx', 'xls'], key=f"bores_up_{ss['bores_n']}")
with c2:
    st.download_button('Download a bore template (.csv)', DEFAULT_BORES[mode].rename(
        columns={'X': XLAB.split(' (')[0], 'Y': YLAB.split(' (')[0]}).to_csv(index=False).encode(),
        file_name='HydroTHEIS_bores_template.csv', mime='text/csv', on_click='ignore')
if up is not None:
    try:
        table = inputs.read_table(up.getvalue(), up.name)
        bt, sched_tab, in_years, notes = inputs.bores_from_table(table)
        ss['bores_src'] = bt[['Name', 'X', 'Y']]
        ss['bores_notes'] = notes
        if sched_tab is not None:
            ss['sched_src'] = sched_tab
            ss['sched_for'] = 'upload'
            ss['sched_in_years'] = in_years
            ss['sched_n'] = ss.get('sched_n', 0) + 1
            ss['sched_kind'] = 'Step changes'
        if 'Rate' in bt.columns:
            ss['season_src'] = bt[['Name', 'Rate']].rename(columns={'Name': 'Bore'})
        ss['bores_n'] += 1
        st.rerun()
    except Exception as exc:
        st.error(f'Could not read the bore file: {exc}')
for note in ss.get('bores_notes', []):
    st.info(note)

bore_table = st.data_editor(
    ss['bores_src'], num_rows='dynamic', width='stretch', hide_index=True, key=f"bores_ed_{ss['bores_n']}",
    column_config={
        'Name': st.column_config.TextColumn('Name', required=True),
        'X': st.column_config.NumberColumn(XLAB, required=True, format='%.6f' if mode == coords.DEGREES else '%.2f'),
        'Y': st.column_config.NumberColumn(YLAB, required=True, format='%.6f' if mode == coords.DEGREES else '%.2f'),
    })
bore_table = bore_table.dropna(subset=['Name', 'X', 'Y'])
bore_table = bore_table[bore_table['Name'].astype(str).str.strip() != '']
bore_names = [str(n).strip() for n in bore_table['Name']]
if not bore_names:
    problem('Add at least one bore.')
if len(set(bore_names)) < len(bore_names):
    problem('Give each bore a different name.')

frame = None
if mode == coords.DEGREES and bore_names:
    notes = coords.check_degrees(bore_table['X'], bore_table['Y'])
    for note in notes:
        st.error(note)
    if notes:
        problem('Fix the bore coordinates.')
    else:
        epsg = coords.utm_epsg(float(bore_table['X'].mean()), float(bore_table['Y'].mean()))
        st.caption(f'Calculated in EPSG:{epsg} ({coords.crs_name(epsg)}).')
        spread = coords.zone_spread_note(bore_table['X'])
        if spread:
            st.warning(spread)
try:
    if mode == coords.LOCAL:
        frame = coords.Frame(mode, None, length_factor)
    elif epsg is not None:
        frame = coords.Frame(mode, epsg)
except coords.CRSError as exc:
    st.error(str(exc))
    problem('Fix the coordinate system.')

c1, c2, _ = st.columns([2, 1, 1])
rw_value = c1.number_input('Bore radius (the closest distance used in the calculation)', value=0.1,
                           min_value=0.001, format='%g', key='rw')
rw_unit = c2.selectbox('Unit', ['m', 'ft'], key='rw_unit')
rw = rw_value * units.LENGTH[rw_unit]

# %% 3. pumping

st.header('3. Pumping')
c1, c2, _ = st.columns([1, 1, 2])
vol_unit = c1.selectbox('Rate: volume', list(units.VOLUME), index=0, key='rate_vol')
per_unit = c2.selectbox('per', list(units.RATE_TIME), index=0, key='rate_time')
RATE = units.rate_label(vol_unit, per_unit)
rate_f = units.rate_factor(vol_unit, per_unit)
st.caption(f'Rates in {RATE}. Positive for pumping, negative for injection.')

KINDS = ['Step changes', 'Repeating season']
ss.setdefault('sched_kind', KINDS[0])
kind = st.radio('Schedule', KINDS, horizontal=True, key='sched_kind',
                help='Step changes: each bore has rates that start at set times and hold until the next change. '
                     'Repeating season: each bore pumps at one rate in the chosen months, every year.')
stages = {}
schedule_text = kind
if kind == 'Step changes':
    c1, _ = st.columns([1, 3])
    TIME_UNITS = list(units.TIME)
    if ss.pop('sched_in_years', False):
        ss['sched_time_unit'] = 'years'
    ss.setdefault('sched_time_unit', 'years')
    t_unit = c1.selectbox('Unit of the start times', TIME_UNITS, key='sched_time_unit')
    t_f = units.TIME[t_unit]
    st.caption('One row for each change in rate: the bore, the time the rate starts (from the start of the '
               'calculation) and the rate. Each rate holds until the next row for that bore; a rate of 0 stops '
               'it. Upload a table in this form (Bore, Start time, Rate), or one row per bore with a column '
               'for each start time.')
    ss.setdefault('sched_n', 0)
    if 'sched_src' not in ss or ss.get('sched_for') is None:
        rows = [{'Bore': b, 'Start time': 0.0, 'Rate': 15.0} for b in bore_names]
        rows += [{'Bore': b, 'Start time': 20.0, 'Rate': 0.0} for b in bore_names]
        ss['sched_src'] = pd.DataFrame(rows)
        ss['sched_for'] = tuple(bore_names)
    c1, c2 = st.columns(2)
    with c1:
        sup = st.file_uploader('Upload a schedule (CSV or Excel)', type=['csv', 'xlsx', 'xls'],
                               key=f"sched_up_{ss['sched_n']}")
    with c2:
        tmpl, tmpl_text = schedule.template(bore_names, t_unit, RATE)
        st.download_button('Download a schedule template (.csv)', tmpl.to_csv(index=False).encode(),
                           file_name='HydroTHEIS_schedule_template.csv', mime='text/csv', on_click='ignore',
                           help=tmpl_text)
        if st.button('Reset the schedule (each bore at 15 from time 0, off at 20)'):
            ss.pop('sched_for', None)
            ss['sched_n'] += 1
            st.rerun()
    if sup is not None:
        try:
            long, in_years = inputs.schedule_from_table(inputs.read_table(sup.getvalue(), sup.name))
            ss['sched_src'] = long
            ss['sched_for'] = 'upload'
            if in_years:
                ss['sched_in_years'] = True
            ss['sched_n'] += 1
            st.rerun()
        except Exception as exc:
            st.error(f'Could not read the schedule: {exc}')
    sched_table = st.data_editor(
        ss['sched_src'], num_rows='dynamic', width='stretch', hide_index=True, key=f"sched_ed_{ss['sched_n']}",
        column_config={
            'Bore': st.column_config.SelectboxColumn('Bore', options=bore_names or [''], required=True),
            'Start time': st.column_config.NumberColumn(f'Start time ({t_unit})', min_value=0.0, required=True),
            'Rate': st.column_config.NumberColumn(f'Rate ({RATE})', required=True),
        })
    try:
        stages, sched_notes = schedule.from_table(sched_table, bore_names, t_f, rate_f)
        for note in sched_notes:
            st.caption(note)
    except schedule.ScheduleError as exc:
        st.error(str(exc))
        problem('Fix the pumping schedule.')
    schedule_text = f'Step changes (times in {t_unit}, rates in {RATE})'
else:
    t_unit, t_f = 'years', YR
    c1, c2 = st.columns([3, 1])
    chosen = c1.multiselect('Months with pumping', schedule.MONTHS, default=schedule.MONTHS[4:10], key='season_months')
    years = c2.number_input('Years of pumping', value=20, min_value=1, max_value=200, step=1, key='season_years')
    months = [schedule.MONTHS.index(m) + 1 for m in chosen]
    if not months:
        problem('Choose at least one month with pumping.')
    src = ss.get('season_src')
    if src is None or list(src['Bore']) != bore_names:
        old = {} if src is None else dict(zip(src['Bore'], src['Rate']))
        src = pd.DataFrame({'Bore': bore_names, 'Rate': [old.get(b, 15.0) for b in bore_names]})
        ss['season_src'] = src
    rate_table = st.data_editor(src, width='stretch', hide_index=True, key=f'season_ed_{len(bore_names)}',
                                disabled=['Bore'],
                                column_config={'Rate': st.column_config.NumberColumn(f'Rate while pumping ({RATE})',
                                                                                     required=True)})
    st.caption('The calculation starts on 1 January. Each month is taken as one twelfth of a year (30.44 days).')
    stages = schedule.seasonal(dict(zip(rate_table['Bore'], rate_table['Rate'].fillna(0.0))), months, years, rate_f)
    schedule_text = f"Pumping in {', '.join(chosen)} for {years} years at the rates in the table ({RATE})"

if stages and not any(t.size for t, _ in stages.values()):
    problem('None of the bores pumps. Add rates to the schedule.')

with st.expander('Show the pumping schedule'):
    if stages and any(t.size for t, _ in stages.values()):
        last = schedule.last_change(stages)
        fig = plots.pumping(stages, max(last * 1.25, t_f * 1.0, 1.0), t_unit, t_f, RATE, rate_f)
        st.pyplot(fig)
        plt.close(fig)

# %% 4. aquifer

st.header('4. Aquifer and uncertainty')


def value_with_unit(label, default, options, key, disabled=False, help=None, min_value=0.0):
    c_v, c_u = st.columns([3, 1])
    unit = c_u.selectbox('Unit', list(options), key=f'{key}_unit', disabled=disabled)
    value = c_v.number_input(label, value=default, min_value=min_value, format='%g', key=f'{key}_value',
                             disabled=disabled, help=help)
    return value, unit, options[unit]


st.subheader('Transmissivity')
t_mode = st.radio('Enter', ['Transmissivity, T', 'Hydraulic conductivity K and saturated thickness b'],
                  horizontal=True, key='t_mode')
if t_mode.startswith('Transmissivity'):
    T_val, T_unit, T_f = value_with_unit('Transmissivity, T (median)', 190.0, units.TRANSMISSIVITY, 'T')
    T0 = T_val * T_f
    b_from_K = None
    T_show_unit, T_show_f = T_unit, T_f
    t_entered = f'T = {T_val:g} {T_unit}'
else:
    K_val, K_unit, K_f = value_with_unit('Hydraulic conductivity, K (median)', 10.0, units.CONDUCTIVITY, 'K')
    bK_val, bK_unit, bK_f = value_with_unit('Saturated thickness, b', 20.0, units.LENGTH, 'bK')
    T0 = K_val * K_f * bK_val * bK_f
    b_from_K = bK_val * bK_f
    T_show_unit, T_show_f = 'm²/d', 1.0
    t_entered = f'K = {K_val:g} {K_unit}, b = {bK_val:g} {bK_unit}'
    st.caption(f'T = K × b = {T0:,.4g} m²/d. The uncertainty below applies to K (and so to T); b is held fixed.')


def uncertainty_inputs(key, label, median, unit_label, scale, default_mode, default_lo, default_hi, default_factor):
    # returns a spec (in calculation units) and a text description
    c1, c2, c3 = st.columns([2, 1, 1])
    m = c1.selectbox(f'Uncertainty in {label}', U.MODES, index=U.MODES.index(default_mode), key=f'{key}_umode')
    if m == U.RANGE:
        lo = c2.number_input(f'Low ({unit_label})', value=default_lo, min_value=0.0, format='%g', key=f'{key}_lo')
        hi = c3.number_input(f'High ({unit_label})', value=default_hi, min_value=0.0, format='%g', key=f'{key}_hi')
        return U.spec(U.RANGE, median * scale, lo * scale, hi * scale, name=label), \
            f'median {median:g}, low {lo:g}, high {hi:g} {unit_label}'
    if m == U.FACTOR:
        f = c2.number_input('Factor (× and ÷)', value=default_factor, min_value=1.0001, format='%g', key=f'{key}_f')
        return U.spec(U.FACTOR, median * scale, factor=f, name=label), f'median {median:g} {unit_label}, ×÷ {f:g}'
    return U.spec(U.FIXED, median * scale, name=label), f'{median:g} {unit_label}, fixed'


pT = pS = None
try:
    if t_mode.startswith('Transmissivity'):
        pT, T_text = uncertainty_inputs('T', 'T', T_val, T_unit, T_f, U.RANGE, 60.0, 600.0, 3.0)
    else:
        pK, T_text = uncertainty_inputs('K', 'K', K_val, K_unit, K_f, U.RANGE, K_val / 3, K_val * 3, 3.0)
        pT = dict(pK, median=pK['median'] * b_from_K, low=pK['low'] * b_from_K, high=pK['high'] * b_from_K)
except U.UncertaintyError as exc:
    st.error(str(exc))
    problem('Fix the transmissivity range.')

st.subheader('Storativity')
s_mode = st.radio('Enter', ['Storage coefficient (or specific yield), S',
                            'Specific storage Ss and aquifer thickness b'], horizontal=True, key='s_mode')
if s_mode.startswith('Storage'):
    S_val = st.number_input('Storage coefficient, S (median)', value=0.04, min_value=0.0, max_value=1.0,
                            format='%g', key='S_value',
                            help='For an unconfined aquifer, the specific yield (typically 0.01 to 0.3). For a confined '
                                 'aquifer, typically 1e-5 to 1e-3.')
    S0 = S_val
    s_entered = f'S = {S_val:g}'
    try:
        pS, S_text = uncertainty_inputs('S', 'S', S_val, '-', 1.0, U.RANGE, 0.01, 0.17, 3.0)
    except U.UncertaintyError as exc:
        st.error(str(exc))
        problem('Fix the storativity range.')
else:
    Ss_val, Ss_unit, Ss_f = value_with_unit('Specific storage, Ss (median)', 1e-5, units.SPECIFIC_STORAGE, 'Ss')
    bS_val, bS_unit, bS_f = value_with_unit('Aquifer thickness, b', 50.0, units.LENGTH, 'bS')
    S0 = Ss_val * Ss_f * bS_val * bS_f
    s_entered = f'Ss = {Ss_val:g} {Ss_unit}, b = {bS_val:g} {bS_unit}'
    st.caption(f'S = Ss × b = {S0:.4g}. The uncertainty below applies to Ss; b is held fixed.')
    try:
        pSs, S_text = uncertainty_inputs('Ss', 'Ss', Ss_val, Ss_unit, Ss_f, U.FACTOR, Ss_val / 3, Ss_val * 3, 3.0)
        k_ = bS_val * bS_f
        pS = dict(pSs, median=pSs['median'] * k_, low=pSs['low'] * k_, high=pSs['high'] * k_)
    except U.UncertaintyError as exc:
        st.error(str(exc))
        problem('Fix the storativity range.')
if not (T0 > 0 and S0 > 0):
    problem('T and S must be greater than zero.')

st.subheader('Sampling')
c1, c2 = st.columns(2)
p_lo = c1.number_input('Low percentile', value=5.0, min_value=0.5, max_value=49.5, step=5.0, format='%g', key='p_lo')
p_hi = c2.number_input('High percentile', value=95.0, min_value=50.5, max_value=99.5, step=5.0, format='%g', key='p_hi')
st.caption(f'The low and high values above are the {p_lo:g}th and {p_hi:g}th percentiles, and the results are '
           'reported at the same percentiles.')
c1, c2, c3 = st.columns(3)
n_samples = c1.number_input('Number of samples', value=300, min_value=20, max_value=2000, step=50, key='n_samples',
                            help='More samples give smoother percentile bands but take longer. 300 is enough for the '
                                 '5th and 95th percentiles to within a few percent.')
seed = c2.number_input('Random seed', value=1, min_value=0, step=1, key='seed',
                       help='The same seed gives the same samples, so a run can be repeated exactly.')
correlated = c3.checkbox('Correlate T and S', value=False, key='correlated')
rho = 0.0
if correlated:
    rho = st.slider('Correlation between ln T and ln S', -0.95, 0.95, 0.5, 0.05, key='rho',
                    help='Positive: higher T tends to come with higher S. Applied to the normal scores of the two '
                         'distributions.')
uncertain = pT is not None and pS is not None and U.is_uncertain(pT, pS)
T_samples = S_samples = None
if pT is not None and pS is not None:
    try:
        if uncertain:
            T_samples, S_samples, s_notes = U.sample(pT, pS, n_samples, p_lo, p_hi, rho, int(seed))
            for note in s_notes:
                st.caption(note)
            with st.expander('Show the samples of T and S'):
                fig = plots.samples(T_samples, S_samples, T0, S0, T_show_unit, T_show_f, p_lo, p_hi)
                st.pyplot(fig)
                plt.close(fig)
                st.caption(f'T: {p_lo:g}th percentile {U.quantile(pT, p_lo, p_lo, p_hi) / T_show_f:,.4g}, '
                           f'median {pT["median"] / T_show_f:,.4g}, {p_hi:g}th {U.quantile(pT, p_hi, p_lo, p_hi) / T_show_f:,.4g} '
                           f'{T_show_unit}. S: {U.quantile(pS, p_lo, p_lo, p_hi):.3g}, {pS["median"]:.3g}, '
                           f'{U.quantile(pS, p_hi, p_lo, p_hi):.3g}. The diffusivity T/S controls how fast the '
                           'drawdown spreads.')
    except U.UncertaintyError as exc:
        st.error(str(exc))
        problem('Fix the sampling settings.')

st.subheader('Unconfined aquifer')
jacob_on = st.checkbox('Apply the Jacob (1944) correction for an unconfined aquifer', value=False, key='jacob')
b_jacob = None
if jacob_on:
    default_b = (b_from_K / units.LENGTH['m']) if b_from_K else 50.0
    bj_val, bj_unit, bj_f = value_with_unit('Saturated thickness before pumping, b', default_b, units.LENGTH, 'bJ')
    b_jacob = bj_val * bj_f
    if not b_jacob > 0:
        problem('The saturated thickness must be greater than zero.')
    st.caption('Use S as the specific yield. Drawdown above about a quarter of b is outside the range where the '
               'correction is reliable.')

# %% 5. boundaries

st.header('5. Boundaries (optional)')
st.caption('Up to two straight lines, each given by two points in the same coordinates as the bores. The lines '
           'are treated as infinitely long. Two lines must be parallel, or meet at 90, 60, 45 ... degrees '
           '(180/n) around the bores. Every bore must be on the same side of each line.')
ss.setdefault('lines_src', pd.DataFrame({'Name': pd.Series(dtype=str), 'Type': pd.Series(dtype=str),
                                         'X1': pd.Series(dtype=float), 'Y1': pd.Series(dtype=float),
                                         'X2': pd.Series(dtype=float), 'Y2': pd.Series(dtype=float)}))
ss.setdefault('lines_n', 0)
if ss.get('lines_mode') != mode:
    ss['lines_src'] = ss['lines_src'].iloc[0:0]
    ss['lines_mode'] = mode
    ss['lines_n'] += 1
fmt = '%.6f' if mode == coords.DEGREES else '%.2f'
line_table = st.data_editor(
    ss['lines_src'], num_rows='dynamic', width='stretch', hide_index=True, key=f"lines_ed_{ss['lines_n']}",
    column_config={
        'Name': st.column_config.TextColumn('Name', default='Boundary'),
        'Type': st.column_config.SelectboxColumn('Type', options=boundaries.KINDS, default=boundaries.NO_FLOW,
                                                 required=True),
        'X1': st.column_config.NumberColumn(f'{XLAB.split(" (")[0]} 1', format=fmt),
        'Y1': st.column_config.NumberColumn(f'{YLAB.split(" (")[0]} 1', format=fmt),
        'X2': st.column_config.NumberColumn(f'{XLAB.split(" (")[0]} 2', format=fmt),
        'Y2': st.column_config.NumberColumn(f'{YLAB.split(" (")[0]} 2', format=fmt),
    })
line_table = line_table.dropna(subset=['X1', 'Y1', 'X2', 'Y2'])
if len(line_table) > boundaries.MAX_LINES:
    problem(f'Up to {boundaries.MAX_LINES} boundary lines.')


def make_lines():
    out = []
    for i, row in line_table.reset_index(drop=True).iterrows():
        x, y = frame.to_calc([row['X1'], row['X2']], [row['Y1'], row['Y2']])
        name = str(row['Name']) if pd.notna(row['Name']) and str(row['Name']).strip() else f'Boundary {i + 1}'
        kind = row['Type'] if row['Type'] in boundaries.KINDS else boundaries.NO_FLOW
        out.append(boundaries.Line(x[0], y[0], x[1], y[1], kind, name))
    return out


# %% 6. outputs

st.header('6. Outputs')
c1, c2 = st.columns([2, 1])
central = c1.radio('Middle line and middle map', engine.CENTRAL, key='central', disabled=not uncertain)
dd_unit = c2.selectbox('Drawdown unit', list(units.DRAWDOWN), key='dd_unit')
dd_f = units.DRAWDOWN[dd_unit]
invert = st.checkbox('Drawdown increasing downwards on the plots', value=True, key='invert')

# defaults that follow the bores
if bore_names and frame is not None:
    bx_in = bore_table['X'].to_numpy(dtype=float)
    by_in = bore_table['Y'].to_numpy(dtype=float)
    cx_in, cy_in = float(bx_in.mean()), float(by_in.mean())
    span_in = max(np.ptp(bx_in), np.ptp(by_in))
    if span_in == 0:
        span_in = 0.02 if mode == coords.DEGREES else 2000.0 / length_factor
else:
    cx_in = cy_in = 0.0
    span_in = 1.0

st.subheader('Time series')
st.caption(f'Up to {MAX_POINTS} points, drawn on the same axes.')
ss.setdefault('pts_n', 0)
if ss.get('pts_mode') != (mode, bool(bore_names)):
    ss['pts_src'] = pd.DataFrame({'Name': ['Obs 1', 'Obs 2'],
                                  'X': [cx_in + 0.6 * span_in, cx_in - 1.5 * span_in],
                                  'Y': [cy_in, cy_in - 0.8 * span_in]})
    ss['pts_mode'] = (mode, bool(bore_names))
    ss['pts_n'] += 1
pts_table = st.data_editor(
    ss['pts_src'], num_rows='dynamic', width='stretch', hide_index=True, key=f"pts_ed_{ss['pts_n']}",
    column_config={'Name': st.column_config.TextColumn('Name', required=True),
                   'X': st.column_config.NumberColumn(XLAB, required=True, format=fmt),
                   'Y': st.column_config.NumberColumn(YLAB, required=True, format=fmt)})
pts_table = pts_table.dropna(subset=['X', 'Y']).head(MAX_POINTS)
c1, c2, c3 = st.columns(3)
ts_len = c1.number_input('Length of the time series', value=30.0, min_value=1e-6, format='%g', key='ts_len')
ts_unit = c2.selectbox('Time unit', list(units.TIME), index=3, key='ts_unit')
log_time = c3.checkbox('Logarithmic time axis', value=False, key='log_time')

st.subheader('Cross section')
st.caption('A straight line from A to A\'. Drawdown is plotted along it at up to six times.')
c1, c2, c3, c4 = st.columns(4)
ax_ = c1.number_input(f'A: {XLAB}', value=round(cx_in - 2.0 * span_in, 6), format='%.6f' if mode == coords.DEGREES else '%.1f', key=f'secAx_{mode}')
ay_ = c2.number_input(f'A: {YLAB}', value=round(cy_in, 6), format='%.6f' if mode == coords.DEGREES else '%.1f', key=f'secAy_{mode}')
bx_ = c3.number_input(f"A': {XLAB}", value=round(cx_in + 2.0 * span_in, 6), format='%.6f' if mode == coords.DEGREES else '%.1f', key=f'secBx_{mode}')
by_ = c4.number_input(f"A': {YLAB}", value=round(cy_in, 6), format='%.6f' if mode == coords.DEGREES else '%.1f', key=f'secBy_{mode}')
c1, c2, c3 = st.columns([2, 1, 1])
sec_times_text = c1.text_input('Times, separated by commas', value='1, 5, 10, 20, 30', key='sec_times')
sec_unit = c2.selectbox('Time unit ', list(units.TIME), index=3, key='sec_unit')
dist_unit = c3.selectbox('Distance unit', ['km', 'm', 'ft'], key='dist_unit')
sec_times, bad = [], []
for part in sec_times_text.replace(';', ',').split(','):
    part = part.strip()
    if not part:
        continue
    try:
        v = float(part)
        if v > 0:
            sec_times.append(v)
        else:
            bad.append(part)
    except ValueError:
        bad.append(part)
sec_times = sorted(set(sec_times))[:MAX_SECTION_TIMES]
if bad:
    st.caption('Not used: ' + ', '.join(bad))
do_section = bool(sec_times) and (ax_, ay_) != (bx_, by_)

st.subheader('Map')
c1, c2, c3 = st.columns(3)
map_time = c1.number_input('Time of the map', value=10.0, min_value=1e-6, format='%g', key='map_time')
map_unit = c2.selectbox('Time unit  ', list(units.TIME), index=3, key='map_unit')
n_long = c3.slider('Cells along the longer side', 50, 300, 150, 10, key='n_long',
                   help='More cells give smoother maps but take longer. The cell size is rounded to 1, 2, 2.5 or 5 '
                        'times a power of ten.')
pad_mode = st.radio('Map extent', ['Automatic', 'Margin around the bores', 'Set by hand'], horizontal=True,
                    key='pad_mode')
pad_m = None
box_in = None
if pad_mode == 'Margin around the bores':
    c1, c2, _ = st.columns([2, 1, 1])
    pad_v = c1.number_input('Margin', value=10.0, min_value=0.0, format='%g', key='pad_v')
    pad_u = c2.selectbox('Unit ', ['km', 'm', 'ft'], key='pad_u')
    pad_m = pad_v * units.LENGTH[pad_u]
elif pad_mode == 'Set by hand':
    c1, c2, c3, c4 = st.columns(4)
    box_in = (c1.number_input(f'West: {XLAB}', value=round(cx_in - 3 * span_in, 6), format=fmt, key=f'bw_{mode}'),
              c2.number_input(f'East: {XLAB}', value=round(cx_in + 3 * span_in, 6), format=fmt, key=f'be_{mode}'),
              c3.number_input(f'South: {YLAB}', value=round(cy_in - 3 * span_in, 6), format=fmt, key=f'bs_{mode}'),
              c4.number_input(f'North: {YLAB}', value=round(cy_in + 3 * span_in, 6), format=fmt, key=f'bn_{mode}'))
    if not (box_in[1] > box_in[0] and box_in[3] > box_in[2]):
        problem('The map extent is empty: east must be greater than west and north greater than south.')


def map_box_calc():
    # (xmin, xmax, ymin, ymax) in calculation metres
    bx, by = frame.to_calc(bore_table['X'], bore_table['Y'])
    if box_in is not None:
        ex = np.r_[np.linspace(box_in[0], box_in[1], 11), np.linspace(box_in[0], box_in[1], 11),
                   np.full(11, box_in[0]), np.full(11, box_in[1])]
        ey = np.r_[np.full(11, box_in[2]), np.full(11, box_in[3]), np.linspace(box_in[2], box_in[3], 11),
                   np.linspace(box_in[2], box_in[3], 11)]
        x, y = frame.to_calc(ex, ey)
        return float(x.min()), float(x.max()), float(y.min()), float(y.max())
    span = float(np.ptp(bx) + np.ptp(by))
    d_hi = float(np.percentile(T_samples / S_samples, p_hi)) if uncertain and T_samples is not None else None
    pad = pad_m if pad_m is not None else engine.auto_padding(T0, S0, map_time * units.TIME[map_unit], span, d_hi)
    return float(bx.min() - pad), float(bx.max() + pad), float(by.min() - pad), float(by.max() + pad)


# plan of the set-up
lines = []
if frame is not None and bore_names:
    try:
        lines = make_lines()
        bxc, byc = frame.to_calc(bore_table['X'], bore_table['Y'])
        for ln in lines:
            ln.orient(bxc, byc)
        boundaries.check(lines)
    except boundaries.BoundaryError as exc:
        st.error(str(exc))
        problem('Fix the boundaries.')
        lines = []
    if pts_table is not None and len(pts_table) and lines:
        px_, py_ = frame.to_calc(pts_table['X'], pts_table['Y'])
        if not boundaries.inside(lines, px_, py_).all():
            st.warning('A time series point is beyond a boundary, so it has no result.')
    try:
        mb = map_box_calc()
        ex = np.array([mb[0], mb[1], mb[1], mb[0]])
        ey = np.array([mb[2], mb[2], mb[3], mb[3]])
        ea, eb = frame.from_calc(ex, ey)
        box_plot = (float(ea.min()), float(ea.max()), float(eb.min()), float(eb.max()))
    except Exception:
        box_plot = None
    with st.expander('**Plan of the set-up**', expanded=True):
        fig = plots.plan(list(zip(bore_names, bore_table['X'], bore_table['Y'])),
                         list(zip(pts_table['Name'].astype(str), pts_table['X'], pts_table['Y'])),
                         (ax_, ay_, bx_, by_) if do_section else None,
                         [(str(r['Name']), r['Type'] if r['Type'] in boundaries.KINDS else boundaries.NO_FLOW,
                           r['X1'], r['Y1'], r['X2'], r['Y2']) for _, r in line_table.iterrows()],
                         box_plot, geographic=mode == coords.DEGREES,
                         unit='m' if mode == coords.PROJECTED else length_unit)
        st.pyplot(fig)
        plt.close(fig)
        st.caption('The dashed box is the map extent at the chosen map time.')

# %% 7. run

st.header('7. Run')
c1, c2 = st.columns(2)
FIGURE_DPI = c1.radio('Figure download resolution (dpi)', [300, 600], horizontal=True, key='dpi')
for p_ in dict.fromkeys(ss['_problems']):
    st.info(p_)

if st.button('Run', type='primary', disabled=bool(ss['_problems'])):
    try:
        with st.status('Calculating ...', expanded=False) as status:
            bxc, byc = frame.to_calc(bore_table['X'], bore_table['Y'])
            bores = [dict(name=n, x=float(x), y=float(y)) for n, x, y in zip(bore_names, bxc, byc)]
            run_lines = make_lines()
            model = engine.Model(bores, stages, run_lines, rw=rw, T0=pT['median'], S0=pS['median'],
                                 T=T_samples, S=S_samples, b=b_jacob)
            res = dict(frame=frame, bores=bores, stages=stages, lines=run_lines, mode=mode, RATE=RATE, rate_f=rate_f,
                       t_unit=t_unit, t_f=t_f, dd_unit=dd_unit, dd_f=dd_f, p_lo=p_lo, p_hi=p_hi, central=central,
                       uncertain=uncertain, invert=invert, notes=[], T=T_samples, S=S_samples, T0=T0, S0=S0,
                       T_show_unit=T_show_unit, T_show_f=T_show_f, boundary_text=model.boundary_text)
            label_c = central if uncertain else 'Input T and S'
            res['central_label'] = label_c

            # time series
            if len(pts_table):
                status.update(label='Time series ...')
                tf = units.TIME[ts_unit]
                t_end = ts_len * tf
                times = np.geomspace(t_end * 1e-4, t_end, 241) if log_time else np.linspace(0.0, t_end, 241)
                px, py = frame.to_calc(pts_table['X'], pts_table['Y'])
                r_ts = model.at_points(px, py, times, p_lo, p_hi, central)
                res['ts'] = dict(times=times, r=r_ts, names=list(pts_table['Name'].astype(str)), unit=ts_unit, f=tf,
                                 log=log_time, xy_in=list(zip(pts_table['X'], pts_table['Y'])))
            # cross section
            if do_section:
                status.update(label='Cross section ...')
                sf = units.TIME[sec_unit]
                (sx0, sx1), (sy0, sy1) = frame.to_calc([ax_, bx_], [ay_, by_])
                xs, ys, dist = engine.transect(sx0, sy0, sx1, sy1)
                r_sec = model.along(xs, ys, np.array(sec_times) * sf, p_lo, p_hi, central)
                res['sec'] = dict(x=xs, y=ys, dist=dist, times=np.array(sec_times) * sf, unit=sec_unit, f=sf, r=r_sec,
                                  near=engine.bores_near_transect(bores, sx0, sy0, sx1, sy1,
                                                                  0.01 * float(dist[-1])),
                                  crossings=engine.crossings(run_lines, sx0, sy0, sx1, sy1),
                                  dist_unit=dist_unit, dist_f=units.LENGTH[dist_unit],
                                  ends=((ax_, ay_), (bx_, by_)))
            # maps
            status.update(label='Maps ...')
            mf = units.TIME[map_unit]
            xmin, xmax, ymin, ymax = map_box_calc()
            xc, yc, X, Y, step = engine.make_grid(xmin, xmax, ymin, ymax, n_long)
            if uncertain and T_samples.size * X.size > engine.MAX_MAP_VALUES:
                raise engine.ModelError(f'{T_samples.size} samples × {X.size:,} cells is too many for the maps '
                                        f'(limit {engine.MAX_MAP_VALUES:,.0f}). Use fewer cells or fewer samples.')
            r_map = model.maps(X, Y, map_time * mf, p_lo, p_hi, central)
            res['map'] = dict(xc=xc, yc=yc, X=X, Y=Y, step=step, t=map_time * mf, t_text=f'{map_time:g} {map_unit}',
                              r=r_map)
            if model.image_note:
                res['notes'].append(model.image_note)
            n_img = len(model.sources) - len(model.real)
            if run_lines:
                res['notes'].append(f'Boundaries: {model.boundary_text}, using {n_img} image bore(s).')
            status.update(label='Done', state='complete')

        # settings for the workbook
        settings = [('App', f'{APP_NAME} version {APP_VERSION}'), ('Run date', dt.date.today().isoformat()),
                    ('Coordinates', frame.describe()), ('Number of pumping bores', len(bores)),
                    ('Bore radius', f'{rw:g} m'), ('Pumping schedule', schedule_text),
                    ('Transmissivity', t_entered), ('Transmissivity uncertainty', T_text if pT else ''),
                    ('Storativity', s_entered), ('Storativity uncertainty', S_text if pS else ''),
                    ('Median T used (m²/d)', f"{pT['median']:g}"), ('Median S used', f"{pS['median']:g}"),
                    ('Percentiles', f'{p_lo:g} and {p_hi:g}'),
                    ('Samples', f'{n_samples} (Latin hypercube, seed {int(seed)})' if uncertain else 'None (no uncertainty)'),
                    ('Correlation of ln T and ln S', f'{rho:g}'),
                    ('Middle line and map', res['central_label']),
                    ('Jacob correction', f'saturated thickness {b_jacob:g} m' if b_jacob else 'Not applied'),
                    ('Boundaries', model.boundary_text),
                    ('Drawdown unit', dd_unit)]
        for ln in run_lines:
            settings.append((f'Boundary: {ln.name}', f'{ln.kind}, through ({ln.x1:.2f}, {ln.y1:.2f}) and '
                                                     f'({ln.x2:.2f}, {ln.y2:.2f}) in calculation metres'))
        if 'map' in res:
            settings += [('Map time', res['map']['t_text']), ('Map cell size (m)', f"{res['map']['step']:g}"),
                         ('Map cells', f"{res['map']['X'].shape[1]} × {res['map']['X'].shape[0]}")]
        res['settings'] = pd.DataFrame(settings, columns=['Setting', 'Value']).astype({'Value': str})
        ss['result'] = res
        new_total = run_counter.increment_runs()
        if new_total is not None:
            ss['run_count'] = new_total
    except (engine.ModelError, boundaries.BoundaryError, schedule.ScheduleError, U.UncertaintyError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f'Run failed: {type(exc).__name__}: {exc}')

# %% 8. results

FIGURES = {}


def show(fig, name, watermark=True):
    if watermark:
        plots.add_watermark(fig)
    buffer = io.BytesIO()
    fig.savefig(buffer, format='png', dpi=FIGURE_DPI, bbox_inches='tight')
    if hasattr(fig, 'number'):
        plt.close(fig)
    FIGURES[name] = buffer.getvalue()
    st.image(FIGURES[name], width='stretch')
    st.download_button(f'Download PNG ({FIGURE_DPI} dpi)', FIGURES[name], file_name=f'{name}.png',
                       mime='image/png', key=f'download_{name}', on_click='ignore')


def map_layer_upload(slot, label, types, reader):
    # one uploaded map layer kept in ss[slot] as (description, data). A file with no coordinate
    # system waits in slot + '_pending' until the user gives an EPSG code
    ss.setdefault(slot + '_n', 0)
    if ss.get(slot):
        st.markdown(f'**Loaded:** {ss[slot][0]}')
        if st.button('Remove', key=slot + '_remove'):
            ss.pop(slot)
            st.rerun()
        return
    pending = ss.get(slot + '_pending')
    if pending:
        st.warning(pending[1])
        code = st.number_input('EPSG code of the file (e.g. 7853 for GDA2020 / MGA zone 53, 28353 for GDA94 / MGA '
                               'zone 53, 4283 for GDA94 latitude and longitude)', min_value=1024, max_value=999999,
                               value=4326, step=1, key=slot + '_epsg')
        c1, c2 = st.columns(2)
        if c1.button('Use this EPSG code', key=slot + '_use'):
            try:
                ss[slot] = tuple(reversed(reader(pending[0], epsg=int(code))))
            except maps.MapError as exc:
                st.error(str(exc))
            else:
                ss.pop(slot + '_pending')
                st.rerun()
        if c2.button('Cancel', key=slot + '_cancel'):
            ss.pop(slot + '_pending')
            st.rerun()
        return
    multi = len(types) > 2
    upl = st.file_uploader(label, type=types, accept_multiple_files=multi, key=f'{slot}_up_{ss[slot + "_n"]}')
    files = upl if multi else ([upl] if upl is not None else [])
    if files:
        kept = [maps.Upload(f.name, f.getvalue()) for f in files]
        try:
            out = reader(kept) if multi else reader(kept[0])
        except maps.NeedsCRS as exc:
            ss[slot + '_pending'] = (kept, str(exc))
        except maps.MapError as exc:
            st.error(str(exc))
            return
        except Exception as exc:
            st.error(f'Could not read that file: {exc}')
            return
        else:
            ss[slot] = tuple(reversed(out)) if multi else out
        ss[slot + '_n'] += 1
        st.rerun()


def read_towns_upload(upload):
    buf = io.BytesIO(upload.data)
    buf.name = upload.name
    towns = maps.read_towns(buf)
    return f'{upload.name} ({len(towns)} town(s))', towns


LAYER_COLOURS = ['#FCB711', '#0089D0', '#CC004C']


def map_layers():
    out = []
    for k in range(maps.MAX_LAYERS):
        if ss.get(f'map_poly_{k}'):
            out.append(dict(gdf=ss[f'map_poly_{k}'][1], edge=ss.get(f'poly{k}_edge', LAYER_COLOURS[k]),
                            face=ss.get(f'poly{k}_face', LAYER_COLOURS[k]), alpha=ss.get(f'poly{k}_alpha', 0.0),
                            width=ss.get(f'poly{k}_width', 1.2),
                            label=ss.get(f'poly{k}_label') or f'Layer {k + 1}'))
    return out


if 'result' in ss:
    r = ss['result']
    fr = r['frame']
    ddu, ddf = r['dd_unit'], r['dd_f']
    prefix = 'HydroTHEIS'
    st.header('8. Results')
    st.caption('Change any input and press Run again to update. The map display options below change the map '
               'without running again.')
    for note in r['notes']:
        st.info(note)
    if r['uncertain']:
        st.caption(f"Shaded bands and the outer maps: {r['p_lo']:g}th and {r['p_hi']:g}th percentiles of "
                   f"{len(r['T'])} samples. Lines and the middle map: {r['central_label'][0].lower() + r['central_label'][1:]}.")

    sheets = {}
    bx_in, by_in = fr.from_calc([b['x'] for b in r['bores']], [b['y'] for b in r['bores']])
    sheets['Bores'] = pd.DataFrame({'Bore': [b['name'] for b in r['bores']], XLAB: bx_in, YLAB: by_in,
                                    'x, calculation (m)': [b['x'] for b in r['bores']],
                                    'y, calculation (m)': [b['y'] for b in r['bores']]})
    sheets['Pumping schedule'] = schedule.stage_table(r['stages'], r['t_f'], r['rate_f'], r['t_unit'], r['RATE'])
    if r['uncertain']:
        sheets['T and S samples'] = pd.DataFrame({'Sample': np.arange(1, len(r['T']) + 1),
                                                  'T (m²/d)': r['T'], 'S (-)': r['S'],
                                                  'Diffusivity T/S (m²/d)': r['T'] / r['S']})

    # time series
    if 'ts' in r:
        ts = r['ts']
        st.subheader('Time series')
        fig = plots.time_series(ts['times'], ts['r'], ts['names'], ts['unit'], ts['f'], ddu, ddf, r['p_lo'], r['p_hi'],
                                r['central_label'], stages=r['stages'], rate_unit=r['RATE'], rate_factor=r['rate_f'],
                                invert=r['invert'], log_time=ts['log'])
        show(fig, f'{prefix}_time_series')
        tab = pd.DataFrame({f"Time ({ts['unit']})": ts['times'] / ts['f']})
        rows = []
        for i, name in enumerate(ts['names']):
            tab[f'{name}, drawdown ({ddu})'] = ts['r']['central'][i] / ddf
            if ts['r']['low'] is not None:
                tab[f"{name}, {r['p_lo']:g}th percentile ({ddu})"] = ts['r']['low'][i] / ddf
                tab[f"{name}, {r['p_hi']:g}th percentile ({ddu})"] = ts['r']['high'][i] / ddf
            row = {'Point': name, f'Largest drawdown ({ddu})': np.nanmax(ts['r']['central'][i]) / ddf}
            if ts['r']['high'] is not None:
                row[f"Largest drawdown, {r['p_lo']:g}th percentile ({ddu})"] = np.nanmax(ts['r']['low'][i]) / ddf
                row[f"Largest drawdown, {r['p_hi']:g}th percentile ({ddu})"] = np.nanmax(ts['r']['high'][i]) / ddf
            row[f"Time of the largest drawdown ({ts['unit']})"] = ts['times'][int(np.nanargmax(ts['r']['central'][i]))] / ts['f'] \
                if np.isfinite(ts['r']['central'][i]).any() else np.nan
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        sheets['Time series'] = tab
        if ts['r'].get('dry') is not None and np.any(ts['r']['dry']):
            st.warning('With the input T and S the aquifer is dewatered at a time series point (Jacob correction).')

    # cross section
    if 'sec' in r:
        sec = r['sec']
        st.subheader('Cross section')
        fig = plots.section(sec['dist'], sec['times'], sec['r'], sec['unit'], sec['f'], sec['dist_unit'], sec['dist_f'],
                            ddu, ddf, r['p_lo'], r['p_hi'], r['central_label'], near=sec['near'], invert=r['invert'],
                            crossings=sec['crossings'])
        show(fig, f'{prefix}_cross_section')
        tab = pd.DataFrame({f"Distance from A ({sec['dist_unit']})": sec['dist'] / sec['dist_f']})
        a_in, b_in = fr.from_calc(sec['x'], sec['y'])
        tab[XLAB] = a_in
        tab[YLAB] = b_in
        for j, t in enumerate(sec['times']):
            lab = f"t = {t / sec['f']:g} {sec['unit']}"
            tab[f'{lab}, drawdown ({ddu})'] = sec['r']['central'][:, j] / ddf
            if sec['r']['low'] is not None:
                tab[f"{lab}, {r['p_lo']:g}th percentile ({ddu})"] = sec['r']['low'][:, j] / ddf
                tab[f"{lab}, {r['p_hi']:g}th percentile ({ddu})"] = sec['r']['high'][:, j] / ddf
        sheets['Cross section'] = tab

    # maps
    geotiffs = {}
    grid_csv = None
    if 'map' in r:
        mp = r['map']
        R = mp['r']
        st.subheader(f"Maps at t = {mp['t_text']}")
        if r['uncertain']:
            fields = [R['low'], R['central'], R['high']]
            titles = [f"(a) {r['p_lo']:g}th percentile", f"(b) {r['central_label']}", f"(c) {r['p_hi']:g}th percentile"]
            keys = ['low', 'central', 'high']
        else:
            fields, titles, keys = [R['central']], ['Input T and S'], ['central']
        vmax = float(np.nanmax(fields[-1])) if np.isfinite(np.nanmax(fields[-1])) else 0.0
        default_levels = ', '.join(f'{v:g}' for v in maps.auto_levels(vmax / ddf))

        with st.expander('**Map display options**', expanded=False):
            c1, c2, c3 = st.columns(3)
            geo = fr.geographic
            base = c1.selectbox('Background', maps.BASEMAPS if geo else [maps.PLAIN], key='map_base')
            cmap_name = c2.selectbox('Colours', maps.COLOURMAPS, key='map_cmap')
            alpha = c3.slider('Opacity of the colours', 0.1, 1.0, 0.65, 0.05, key='map_alpha')
            c1, c2, c3 = st.columns(3)
            layout = c1.selectbox('Layout', maps.LAYOUTS, key='map_layout', disabled=len(fields) == 1)
            scale_corner = c2.selectbox('Scale bar', maps.CORNERS, index=3, key='map_scale')
            north_corner = c3.selectbox('North arrow', maps.CORNERS, index=1, key='map_north')
            c1, c2 = st.columns([3, 1])
            levels_text = c1.text_input(f'Contour levels ({ddu}), separated by commas. Leave blank for automatic',
                                        value='', key='map_levels', placeholder=default_levels)
            show_labels = c2.checkbox('Bore names', value=False, key='map_labels')
            if geo:
                st.markdown('**Towns**')
                st.download_button('Download the towns template', maps.towns_template_bytes(),
                                   file_name='HydroTHEIS_towns_template.csv', mime='text/csv', on_click='ignore')
                map_layer_upload('map_towns', 'Upload a towns file (Name, Lat, Lon)', ['csv', 'xlsx'], read_towns_upload)
                st.markdown('**Polygons and lines**')
                st.caption(f'Up to {maps.MAX_LAYERS} layers, for example a management zone, rivers or roads. Each is a '
                           'shapefile as a .zip or as its separate files (.shp, .shx, .dbf and .prj together), a '
                           f'GeoPackage, GeoJSON or KML, up to {maps.MAX_UPLOAD_MB} MB.')
                loaded = [bool(ss.get(f'map_poly_{k}')) for k in range(maps.MAX_LAYERS)]
                for k in range(maps.MAX_LAYERS):
                    if not (loaded[k] or all(loaded[:k])):
                        continue
                    st.markdown(f'Layer {k + 1}')
                    map_layer_upload(f'map_poly_{k}', f'Upload the file(s) for layer {k + 1}', maps.POLY_TYPES,
                                     maps.read_vector)
                    if loaded[k]:
                        c1, c2, c3, c4 = st.columns(4)
                        c1.color_picker('Edge colour', LAYER_COLOURS[k], key=f'poly{k}_edge')
                        c2.color_picker('Fill colour', LAYER_COLOURS[k], key=f'poly{k}_face')
                        c3.slider('Fill opacity', 0.0, 1.0, 0.0, 0.05, key=f'poly{k}_alpha')
                        c4.slider('Edge width', 0.2, 4.0, 1.2, 0.2, key=f'poly{k}_width')
                        st.text_input('Name in the legend', f'Layer {k + 1}', key=f'poly{k}_label')

        levels, lv_msg = maps.parse_levels(levels_text)
        if lv_msg:
            st.caption(lv_msg)
        if not levels:
            levels = maps.auto_levels(vmax / ddf)
        levels = [v for v in levels if v > 0] or maps.auto_levels(vmax / ddf)

        basemap, credit = None, ''
        geo = fr.geographic
        if geo and ss.get('map_base', maps.IMAGERY) == maps.IMAGERY:
            ext = maps.plot_extent(fr, mp['X'], mp['Y'])
            zoom = maps.zoom_choices(ext)[0]
            key = (tuple(round(v, 6) for v in ext), zoom)
            if ss.get('map_tiles', (None,))[0] == key:
                basemap = ss['map_tiles'][1]
            elif ss.get('map_tiles_failed', (None,))[0] == key:
                basemap = None
            else:
                try:
                    with st.spinner('Fetching the imagery ...'):
                        basemap = maps.fetch_basemap(ext, zoom)
                    ss['map_tiles'] = (key, basemap)
                except Exception as exc:
                    ss['map_tiles_failed'] = (key, str(exc)[:200])
                    basemap = None
            if basemap is None:
                st.caption('The imagery could not be fetched (no connection to the Esri server), so the map has a '
                           'white background.')
            else:
                credit = maps.attribution()
        towns = ss['map_towns'][1] if (geo and ss.get('map_towns')) else None
        try:
            fig = maps.drawdown_maps(fields, titles, fr, mp['X'], mp['Y'], levels, ddu, ddf,
                                     cmap_name=ss.get('map_cmap', maps.COLOURMAPS[0]), basemap=basemap,
                                     bores=[(b['name'], b['x'], b['y']) for b in r['bores']], lines=r['lines'],
                                     towns=towns, polys=map_layers() if geo else (), alpha=ss.get('map_alpha', 0.65),
                                     layout=ss.get('map_layout', maps.LAYOUTS[0]),
                                     scale_corner=ss.get('map_scale', 'Bottom right'),
                                     north_corner=ss.get('map_north', 'Top right'),
                                     labels=ss.get('map_labels', False), credit=credit)
            show(fig, f'{prefix}_maps')
        except Exception as exc:
            st.error(f'The map could not be drawn: {type(exc).__name__}: {exc}')
        if R.get('dry') is not None and np.any(R['dry']):
            st.warning('With the input T and S the aquifer is dewatered near the bores (Jacob correction): drawdown '
                       'there is shown as the saturated thickness.')
        if R.get('dry_fraction') is not None and np.nanmax(R['dry_fraction']) > 0:
            st.caption(f"Up to {100 * np.nanmax(R['dry_fraction']):.0f}% of samples dewater some cells.")

        # area above each level
        cell_area = mp['step'] ** 2 / 1e6
        area_rows = []
        for lv in levels:
            row = {f'Drawdown at least ({ddu})': lv}
            for k_, t_ in zip(keys, titles):
                row[f'Area, {t_[4:] if t_.startswith("(") else t_} (km²)'] = \
                    round(float(np.nansum(R[k_] >= lv * ddf)) * cell_area, 3)
            area_rows.append(row)
        area_tab = pd.DataFrame(area_rows)
        st.caption('Area with at least each drawdown (counted over the map cells, so limited by the map extent):')
        st.dataframe(area_tab, hide_index=True, width='stretch')
        sheets['Map areas'] = area_tab

        epsg_out = fr.epsg if fr.geographic else None
        names = {'low': f"p{r['p_lo']:g}", 'central': 'input' if r['central_label'] == engine.INPUT else 'p50',
                 'high': f"p{r['p_hi']:g}"}
        for k_ in keys:
            geotiffs[f"{prefix}_drawdown_{names[k_] if r['uncertain'] else 'input'}_{ddu}.tif"] = \
                outputs.geotiff(R[k_], mp['xc'], mp['yc'], epsg_out, ddf)
        grid_csv = outputs.grid_table(fr, mp['X'], mp['Y'], {t_: R[k_] for k_, t_ in zip(keys, titles)}, ddf,
                                      ddu).to_csv(index=False).encode()
        st.caption(f"GeoTIFFs: {mp['X'].shape[1]} × {mp['X'].shape[0]} cells of {mp['step']:g} m, "
                   + (f'in EPSG:{epsg_out}' if epsg_out else 'with no coordinate system (local x and y)')
                   + f', drawdown in {ddu}, -9999 where there is no value.')

    # downloads
    st.subheader('Downloads')
    xlsx = outputs.workbook(r['settings'], sheets)
    c1, c2 = st.columns(2)
    c1.download_button('Download the workbook (.xlsx)', xlsx, file_name=f'{prefix}.xlsx',
                       mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', type='primary',
                       on_click='ignore')
    for name, data in geotiffs.items():
        c2.download_button(f'Download {name}', data, file_name=name, mime='image/tiff', on_click='ignore',
                           key=f'dl_{name}')
    zip_buffer = io.BytesIO()
    with zipfile.ZipFile(zip_buffer, 'w', zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(f'{prefix}.xlsx', xlsx)
        for name, data in FIGURES.items():
            archive.writestr(f'{name}.png', data)
        for name, data in geotiffs.items():
            archive.writestr(name, data)
        if grid_csv is not None:
            archive.writestr(f'{prefix}_map_grid.csv', grid_csv)
    st.download_button('Download everything (.zip)', zip_buffer.getvalue(), file_name=f'{prefix}_outputs.zip',
                       mime='application/zip', on_click='ignore')
