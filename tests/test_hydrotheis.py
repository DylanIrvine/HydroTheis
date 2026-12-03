# checks of the calculations. No network needed
import math

import numpy as np
import pandas as pd
import pytest
from scipy.special import exp1
from scipy.stats import norm

from hydrotheis import boundaries, coords, engine, outputs, schedule, theis, units
from hydrotheis import uncertainty as U

YR = units.DAYS_PER_YEAR


# %% the well function and the Theis solution
def test_well_function_matches_exp1():
    u = np.geomspace(1e-14, 59.99, 200001)
    rel = np.abs(theis.well_function(u) - exp1(u)) / exp1(u)
    assert rel.max() < 5e-6
    assert theis.well_function(np.array([61.0]))[0] == 0.0


def test_theis_constant_rate():
    # one bore, constant rate: Q / (4 pi T) E1(r² S / 4 T t)
    T, S, Q = 250.0, 2e-4, 1500.0
    r, t = 120.0, 3.5
    m = engine.Model([dict(name='A', x=0.0, y=0.0)], {'A': (np.array([0.0]), np.array([Q]))}, T0=T, S0=S)
    s = m.points([r], [0.0], [t], T, S)[0, 0, 0]
    assert s == pytest.approx(Q / (4 * math.pi * T) * exp1(r * r * S / (4 * T * t)), rel=1e-5)


def test_recovery_is_superposition():
    # pumping for 10 days then stopped: drawdown at day 15 is s(15) - s(5)
    T, S, Q, r = 100.0, 1e-3, 500.0, 50.0
    t_on, dq = schedule.stages_from_steps([0, 10], [Q, 0])
    m = engine.Model([dict(name='A', x=0.0, y=0.0)], {'A': (t_on, dq)}, T0=T, S0=S)
    got = m.points([r], [0.0], [15.0], T, S)[0, 0, 0]
    want = Q / (4 * math.pi * T) * (exp1(r * r * S / (4 * T * 15)) - exp1(r * r * S / (4 * T * 5)))
    assert got == pytest.approx(want, rel=1e-5)


def test_previous_script_logic():
    # the same calculation as multistage_theis_single_time_grid in Theis_2d_v1.2.py:
    # annual rates in ML/yr, K = 190, b = 1, Ss = 0.04, 365-day years, results at year 10
    def old_single(t_out, t_changes, dq, K, b, r, Ss):
        T, S = K * b, Ss * b
        total = np.zeros_like(r)
        for ti, dqi in zip(t_changes, dq):
            tau = t_out - ti
            if tau > 0:
                total += dqi / (4 * np.pi * T) * exp1(S * r * r / (4 * T * tau))
        return total

    rng = np.random.default_rng(3)
    q_ml = rng.uniform(50, 400, 30)
    q = q_ml * 1000.0 / 365.0
    dq_old = np.r_[q[0], np.diff(q)]
    t_changes = np.arange(30) * 365.0
    r = np.geomspace(250.0, 20000.0, 40)
    old = old_single(10 * 365.0, t_changes, dq_old, 190.0, 1.0, r, 0.04)
    t_on, dq = schedule.stages_from_steps(t_changes, q)
    m = engine.Model([dict(name='A', x=0.0, y=0.0)], {'A': (t_on, dq)}, T0=190.0, S0=0.04)
    new = m.points(r, np.zeros_like(r), [10 * 365.0], 190.0, 0.04)[0, :, 0]
    assert np.allclose(new, old, rtol=1e-5)


def test_map_matches_direct_calculation():
    rng = np.random.default_rng(0)
    bores = [dict(name=f'B{i}', x=rng.uniform(-3000, 3000), y=rng.uniform(-2000, 2000)) for i in range(8)]
    st = {b['name']: schedule.stages_from_steps(np.arange(5) * YR, rng.uniform(200, 900, 5)) for b in bores}
    m = engine.Model(bores, st, rw=0.15, T0=150.0, S0=0.02)
    _, _, X, Y, _ = engine.make_grid(-15000, 15000, -12000, 12000, 120)
    field = m.field(X, Y, 3.3 * YR, [150.0], [0.02])[0]
    direct = m.points(X.ravel(), Y.ravel(), [3.3 * YR], 150.0, 0.02)[0, :, 0]
    assert np.max(np.abs(field - direct)) < 2e-3 * direct.max()


def test_mc_maps_and_points_agree():
    T, S, _ = U.sample(U.spec(U.RANGE, 200, 60, 600), U.spec(U.FACTOR, 0.01, factor=3), 64, 5, 95, seed=2)
    bores = [dict(name='A', x=0.0, y=0.0), dict(name='B', x=800.0, y=300.0)]
    st = {'A': schedule.stages_from_steps([0, 400], [1000, 0]), 'B': schedule.stages_from_steps([100], [700])}
    m = engine.Model(bores, st, T0=200.0, S0=0.01, T=T, S=S)
    px, py = np.array([150.0, 2000.0, -900.0]), np.array([40.0, -300.0, 1200.0])
    a = m.at_points(px, py, [365.0], 10, 90)
    b = m.maps(px[None, :], py[None, :], 365.0, 10, 90)
    for k in ('central', 'low', 'high'):
        assert np.allclose(a[k][:, 0], b[k][0], rtol=2e-3, atol=1e-4)


# %% superposition of bores, injection
def test_bores_add_and_injection_cancels():
    st = {'P': (np.array([0.0]), np.array([800.0])), 'I': (np.array([0.0]), np.array([-800.0]))}
    m = engine.Model([dict(name='P', x=-500.0, y=0.0), dict(name='I', x=500.0, y=0.0)], st, T0=300, S0=1e-3)
    # on the line halfway between a pumping and an injecting bore at the same rate, no change
    s = m.points([0.0, 0.0], [0.0, 900.0], [50.0], 300, 1e-3)[0, :, 0]
    assert np.allclose(s, 0.0, atol=1e-12)


# %% boundaries
def test_no_flow_boundary_doubles_at_the_line():
    # a no-flow line through x = 0, bore at x = 400: on the line, drawdown is twice that of the real bore
    line = boundaries.Line(0, -1, 0, 1, boundaries.NO_FLOW, 'wall')
    st = {'A': (np.array([0.0]), np.array([1000.0]))}
    m = engine.Model([dict(name='A', x=400.0, y=0.0)], st, [line], T0=200, S0=1e-3)
    out = m.at_points([0.0, -50.0], [0.0, 0.0], [10.0], 5, 95)
    single = engine.Model([dict(name='A', x=400.0, y=0.0)], st, T0=200, S0=1e-3).points([0.0], [0.0], [10.0], 200, 1e-3)
    assert out['central'][0, 0] == pytest.approx(2 * single[0, 0, 0], rel=1e-9)
    assert np.isnan(out['central'][1, 0])      # beyond the line


def test_constant_head_boundary_is_zero_on_the_line():
    line = boundaries.Line(0, -1, 0, 1, boundaries.CONSTANT_HEAD, 'river')
    st = {'A': (np.array([0.0]), np.array([1000.0]))}
    m = engine.Model([dict(name='A', x=400.0, y=0.0)], st, [line], T0=200, S0=1e-3)
    out = m.at_points([0.0, 0.0], [0.0, 2000.0], [30.0], 5, 95)
    assert np.allclose(out['central'][:, 0], 0.0, atol=1e-12)


def test_wedges_and_parallel_lines():
    bx, by = np.array([100.0]), np.array([100.0])
    st = [dict(name='A', x=100.0, y=100.0, t_on=np.array([0.0]), dq=np.array([1.0]))]
    # right angle: 3 images
    a = boundaries.Line(0, 0, 1, 0)
    b = boundaries.Line(0, 0, 0, 1)
    for ln in (a, b):
        ln.orient(bx, by)
    assert boundaries.check([a, b]).startswith('a wedge of 90')
    assert len(boundaries.images(st, [a, b], 1e6)[0]) == 3
    # 60 degree wedge: 5 images
    c = boundaries.Line(0, 0, math.cos(math.radians(60)), math.sin(math.radians(60)))
    a2 = boundaries.Line(0, 0, 1, 0)
    p = np.array([100.0]), np.array([20.0])
    for ln in (a2, c):
        ln.orient(*p)
    assert '60' in boundaries.check([a2, c])
    st2 = [dict(name='A', x=100.0, y=20.0, t_on=np.array([0.0]), dq=np.array([1.0]))]
    assert len(boundaries.images(st2, [a2, c], 1e6)[0]) == 5
    # mixed types at 60 degrees cannot be represented
    c2 = boundaries.Line(0, 0, math.cos(math.radians(60)), math.sin(math.radians(60)), boundaries.CONSTANT_HEAD)
    c2.orient(*p)
    with pytest.raises(boundaries.BoundaryError):
        boundaries.images(st2, [a2, c2], 1e6)
    # 70 degrees is refused
    d = boundaries.Line(0, 0, math.cos(math.radians(70)), math.sin(math.radians(70)))
    d.orient(*p)
    with pytest.raises(boundaries.BoundaryError):
        boundaries.check([a2, d])
    # parallel lines 1000 m apart: images every 2000 m, both ways
    e = boundaries.Line(0, -500, 1, -500)
    f = boundaries.Line(0, 500, 1, 500)
    q = np.array([0.0]), np.array([0.0])
    for ln in (e, f):
        ln.orient(*q)
    st3 = [dict(name='A', x=0.0, y=0.0, t_on=np.array([0.0]), dq=np.array([1.0]))]
    imgs = boundaries.images(st3, [e, f], 10500.0)[0]
    ys = sorted(round(i['y']) for i in imgs)
    assert ys == [-10000, -9000, -8000, -7000, -6000, -5000, -4000, -3000, -2000, -1000,
                  1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000, 9000, 10000]


def test_bores_must_be_on_one_side():
    line = boundaries.Line(0, -1, 0, 1)
    with pytest.raises(boundaries.BoundaryError):
        line.orient(np.array([-10.0, 10.0]), np.array([0.0, 0.0]))


# %% Jacob correction
def test_jacob_correction():
    b = 40.0
    s_true = np.array([0.0, 1.0, 5.0, 15.0])
    s_theis = s_true - s_true ** 2 / (2 * b)      # Jacob (1944)
    got, dry = theis.jacob(s_theis, b)
    assert np.allclose(got, s_true)
    assert not dry.any()
    got, dry = theis.jacob(np.array([25.0]), b)   # more than b/2: dewatered
    assert dry[0] and got[0] == b


# %% uncertainty
def test_split_lognormal_percentiles():
    p = U.spec(U.RANGE, 200.0, 50.0, 1000.0)
    assert U.quantile(p, 5, 5, 95) == pytest.approx(50.0)
    assert U.quantile(p, 95, 5, 95) == pytest.approx(1000.0)
    assert U.quantile(p, 50, 5, 95) == pytest.approx(200.0)
    T, S, _ = U.sample(p, U.spec(U.FIXED, 0.01), 4000, 5, 95, seed=7)
    assert np.percentile(T, 5) == pytest.approx(50.0, rel=0.03)
    assert np.percentile(T, 95) == pytest.approx(1000.0, rel=0.03)
    assert np.all(S == 0.01)
    f = U.spec(U.FACTOR, 0.05, factor=2.0)
    assert U.quantile(f, 10, 10, 90) == pytest.approx(0.025)


def test_correlation():
    pT = U.spec(U.FACTOR, 100, factor=3)
    pS = U.spec(U.FACTOR, 1e-3, factor=3)
    T, S, _ = U.sample(pT, pS, 3000, 5, 95, rho=0.8, seed=1)
    r = np.corrcoef(np.log(T), np.log(S))[0, 1]
    assert r == pytest.approx(0.8, abs=0.05)
    T, S, _ = U.sample(pT, pS, 3000, 5, 95, rho=0.0, seed=1)
    assert abs(np.corrcoef(np.log(T), np.log(S))[0, 1]) < 0.06


def test_bad_ranges_refused():
    with pytest.raises(U.UncertaintyError):
        U.spec(U.RANGE, 100, 120, 300)
    with pytest.raises(U.UncertaintyError):
        U.spec(U.FACTOR, 100, factor=0.5)


# %% schedules
def test_steps_and_table():
    t, dq = schedule.stages_from_steps([0, 5, 5, 10], [100, 50, 80, 0])
    assert list(t) == [0, 5, 10] and list(dq) == [100, -20, -80]
    table = pd.DataFrame({'Bore': ['A', 'A', 'B'], 'Start time': [0, 2, 1], 'Rate': [10, 0, 5]})
    st, notes = schedule.from_table(table, ['A', 'B', 'C'], YR, units.rate_factor('L', 's'))
    assert st['A'][0].tolist() == [0, 2 * YR]
    assert st['B'][1][0] == pytest.approx(5 * 86.4)
    assert any('C' in n for n in notes)


def test_seasonal():
    st = schedule.seasonal({'A': 10.0}, [11, 12, 1, 2], 2, 1.0)
    t, dq = st['A']
    md = schedule.MONTH_DAYS
    # Jan-Feb on, then Nov to Feb (across the new year), then Nov-Dec of year 2, then off
    assert np.allclose(t, [0, 2 * md, 10 * md, 14 * md, 22 * md, 24 * md])
    assert np.allclose(dq, [10, -10, 10, -10, 10, -10])


def test_wide_year_columns():
    wide = pd.DataFrame({'Name': ['A', 'B'], 'Year_1_ML_per_year': [100, 50], 'Year_2_ML_per_year': [120, 0]})
    long, in_years = schedule.wide_to_long(wide, 'Name')
    assert in_years
    assert long[long['Bore'] == 'A']['Start time'].tolist() == [0, 1]


# %% coordinates and outputs
def test_coordinates_round_trip():
    lon, lat = np.array([134.3, 134.35]), np.array([-20.88, -20.9])
    epsg = coords.utm_epsg(lon.mean(), lat.mean())
    assert epsg == 32753
    fr = coords.Frame(coords.DEGREES, epsg)
    x, y = fr.to_calc(lon, lat)
    a, b = fr.from_calc(x, y)
    assert np.allclose(a, lon) and np.allclose(b, lat)
    with pytest.raises(coords.CRSError):
        coords.check_metric(4326)       # not projected
    with pytest.raises(coords.CRSError):
        coords.check_metric(2227)       # US survey feet
    assert coords.SYSTEMS['MGA, GDA2020 (Australia)']['epsg'](53, True) == 7853


def test_geotiff_written():
    rasterio = pytest.importorskip('rasterio')
    xc, yc = np.arange(5) * 10.0 + 5, np.arange(4) * 10.0 + 5
    grid = np.arange(20.0).reshape(4, 5)
    grid[0, 0] = np.nan
    data = outputs.geotiff(grid, xc, yc, 7853)
    with rasterio.MemoryFile(data) as mem, mem.open() as src:
        band = src.read(1)
        assert src.crs.to_epsg() == 7853
        assert band[-1, 0] == outputs.NODATA      # south-west corner (row 0 of the grid) is at the bottom
        assert band[0, 4] == pytest.approx(19.0)


# %% uploads
def test_example_bore_file_with_annual_volumes():
    import os
    from hydrotheis import inputs
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'examples',
                        'bores_with_annual_volumes_MGA53.csv')
    with open(path, 'rb') as f:
        table = inputs.read_table(f.read(), path)
    bt, sched, in_years, notes = inputs.bores_from_table(table)
    assert len(bt) == 12 and in_years
    st, _ = schedule.from_table(sched, list(bt['Name']), YR, units.rate_factor('ML', 'yr'))
    t_on, dq = st['B01']
    assert t_on[0] == 0 and t_on.max() <= 29 * YR
    # the rate in year 30 equals the Year_30 value
    q30 = schedule.rate_at(t_on, dq, [29.5 * YR])[0] / units.rate_factor('ML', 'yr')
    assert q30 == pytest.approx(table.loc[0, 'Year_30_ML_per_year'])
    fr = coords.Frame(coords.PROJECTED, 7853)
    x, y = fr.to_calc(bt['X'], bt['Y'])
    m = engine.Model([dict(name=n, x=a, y=b) for n, a, b in zip(bt['Name'], x, y)], st, T0=190, S0=0.04)
    _, _, X, Y, _ = engine.make_grid(x.min() - 5000, x.max() + 5000, y.min() - 5000, y.max() + 5000, 60)
    out = m.maps(X, Y, 10 * YR, 5, 95)
    assert np.nanmax(out['central']) > 0
