# superposition over bores, rate changes and image bores, with the T and S samples
#
# points (time series, cross sections): the Theis solution is evaluated directly at every point,
# time and sample.
# maps: for each sample, each source's drawdown is first calculated on a fine set of distances
# (logarithmically spaced, from the bore radius to the far corner of the map) and then interpolated
# onto the grid cells. Drawdown is smooth in ln r, so this matches the direct calculation closely
# (see the tests) and is much faster for many cells, bores and samples

import math

import numpy as np

from . import boundaries, theis

INPUT = 'Input (median) T and S'
P50 = '50th percentile of the samples'
CENTRAL = [INPUT, P50]

N_RADII = 800                 # distances in each radial profile
MAX_CHUNK_VALUES = 4.0e6      # values held at once when evaluating at points
MAX_MAP_VALUES = 2.5e7        # samples x cells for the maps
MAX_CELLS = 160_000


class ModelError(ValueError):
    pass


class Model:
    # bores: list of dict(name, x, y) in calculation metres
    # stages: {name: (t_on days, dq m³/d)}
    # lines: boundaries.Line objects (any orientation; they are pointed at the bores here)
    # rw: bore radius (m), the smallest distance used
    # T0, S0: input (median) values; T, S: samples (arrays), or None for no uncertainty
    # b: saturated thickness for the Jacob correction, or None

    def __init__(self, bores, stages, lines=(), rw=0.1, T0=100.0, S0=1e-4, T=None, S=None, b=None):
        if not bores:
            raise ModelError('Add at least one bore.')
        self.bores = [dict(b_) for b_ in bores]
        self.real = []
        for b_ in self.bores:
            t_on, dq = stages.get(b_['name'], (np.zeros(0), np.zeros(0)))
            b_['t_on'], b_['dq'] = np.asarray(t_on, dtype=float), np.asarray(dq, dtype=float)
            if b_['t_on'].size:
                self.real.append(dict(b_, real=True))
        if not self.real:
            raise ModelError('None of the bores has any pumping.')
        self.lines = list(lines)
        bx = np.array([b_['x'] for b_ in self.bores])
        by = np.array([b_['y'] for b_ in self.bores])
        for line in self.lines:
            line.orient(bx, by)
        self.boundary_text = boundaries.check(self.lines)
        self.rw = float(rw)
        self.T0, self.S0 = float(T0), float(S0)
        self.T = None if T is None else np.asarray(T, dtype=float)
        self.S = None if S is None else np.asarray(S, dtype=float)
        self.b = None if b is None else float(b)
        self.sources = list(self.real)
        self.image_note = None
        self._image_reach = 0.0

    @property
    def uncertain(self):
        return self.T is not None and self.T.size > 1

    def prepare(self, t_max, size):
        # image bores, for times up to t_max (days) over a region of this size (m)
        if not self.lines:
            return
        T_hi = max(self.T0, float(self.T.max()) if self.uncertain else self.T0)
        S_lo = min(self.S0, float(self.S.min()) if self.uncertain else self.S0)
        reach = float(theis.negligible_radius(T_hi, S_lo, t_max)) + 2.0 * size
        if reach <= self._image_reach:
            return
        imgs, self.image_note = boundaries.images(self.real, self.lines, reach)
        self.sources = list(self.real) + imgs
        self._image_reach = reach

    def inside(self, x, y):
        return boundaries.inside(self.lines, x, y)

    def correct(self, s):
        # Jacob correction if a saturated thickness was given. Returns (s, dewatered flags or None)
        if self.b is None:
            return s, None
        return theis.jacob(s, self.b)

    # %% points
    def points(self, px, py, times, T, S):
        # drawdown (n samples, n points, n times) for arrays of T and S (uncorrected)
        px = np.asarray(px, dtype=float).ravel()
        py = np.asarray(py, dtype=float).ravel()
        times = np.asarray(times, dtype=float).ravel()
        T = np.atleast_1d(np.asarray(T, dtype=float))
        S = np.atleast_1d(np.asarray(S, dtype=float))
        order = np.argsort(times, kind='stable')
        ts = times[order]
        out = np.zeros((T.size, px.size, times.size))
        chunk = max(1, int(MAX_CHUNK_VALUES // max(1, px.size * times.size)))
        for k0 in range(0, T.size, chunk):
            Tc = T[k0:k0 + chunk, None, None]
            Sc = S[k0:k0 + chunk, None, None]
            acc = np.zeros((Tc.shape[0], px.size, ts.size))
            for src in self.sources:
                r = np.maximum(np.hypot(px - src['x'], py - src['y']), self.rw)[None, :, None]
                a = r * r * Sc / (4.0 * Tc)                       # u = a / tau
                for tk, q in zip(src['t_on'], src['dq']):
                    j = int(np.searchsorted(ts, tk, side='right'))   # only times after the change
                    if j < ts.size:
                        acc[:, :, j:] += q * theis.well_function(a / (ts[j:] - tk)[None, None, :])
            out[k0:k0 + chunk][:, :, order] = acc / (4.0 * np.pi * Tc)
        return out

    def at_points(self, px, py, times, p_lo, p_hi, central=INPUT):
        # drawdown at points over time: dict(central, low, high, dry) each (n points, n times), NaN outside
        px = np.asarray(px, dtype=float).ravel()
        py = np.asarray(py, dtype=float).ravel()
        times = np.asarray(times, dtype=float).ravel()
        size = float(np.ptp(np.r_[px, [s['x'] for s in self.real]]) + np.ptp(np.r_[py, [s['y'] for s in self.real]]))
        self.prepare(float(times.max()), size)
        base, dry0 = self.correct(self.points(px, py, times, self.T0, self.S0)[0])
        out = dict(central=base, low=None, high=None, p50=None, dry=dry0, dry_fraction=None)
        if self.uncertain:
            stack, dry = self.correct(self.points(px, py, times, self.T, self.S))
            lo, mid, hi = np.percentile(stack, [p_lo, 50.0, p_hi], axis=0)
            out.update(low=lo, high=hi, p50=mid, dry_fraction=None if dry is None else dry.mean(axis=0))
            if central == P50:
                out['central'] = mid
        mask = ~self.inside(px, py)
        for k in ('central', 'low', 'high', 'p50'):
            if out[k] is not None:
                out[k] = np.where(mask[:, None], np.nan, out[k])
        return out

    def along(self, px, py, times, p_lo, p_hi, central=INPUT):
        # drawdown at many points (a cross section) at a few times, by the radial profiles:
        # dict(central, low, high, p50, dry, dry_fraction), each (n points, n times)
        px = np.asarray(px, dtype=float).ravel()
        py = np.asarray(py, dtype=float).ravel()
        times = np.asarray(times, dtype=float).ravel()
        size = float(np.ptp(np.r_[px, [s['x'] for s in self.real]]) + np.ptp(np.r_[py, [s['y'] for s in self.real]]))
        self.prepare(float(times.max()), size)
        keys = ('central', 'low', 'high', 'p50', 'dry', 'dry_fraction')
        cols = {k: [] for k in keys}
        for t in times:
            base, dry0 = self.correct(self.field(px, py, t, [self.T0], [self.S0])[0].astype(float))
            col = dict(central=base, low=None, high=None, p50=None, dry=dry0, dry_fraction=None)
            if self.uncertain:
                stack, dry = self.correct(self.field(px, py, t, self.T, self.S).astype(float))
                lo, mid, hi = np.percentile(stack, [p_lo, 50.0, p_hi], axis=0)
                col.update(low=lo, high=hi, p50=mid, dry_fraction=None if dry is None else dry.mean(axis=0))
                if central == P50:
                    col['central'] = mid
            for k in keys:
                cols[k].append(col[k])
        mask = ~self.inside(px, py)
        out = {}
        for k in keys:
            if cols[k][0] is None:
                out[k] = None
                continue
            v = np.stack(cols[k], axis=1)
            out[k] = v if k == 'dry' else np.where(mask[:, None], np.nan, v)
        return out

    # %% maps
    def _profiles(self, T, S, taus, D, lnr):
        # radial drawdown profiles (n samples, n sources, n radii) for the sources' rate changes
        r2 = np.exp(2.0 * lnr)
        Tc, Sc = T[:, None, None], S[:, None, None]
        u = r2[None, None, :] * Sc / (4.0 * Tc * taus[None, :, None])
        F = theis.well_function(u) / (4.0 * np.pi * Tc)          # (m, ntau, nr)
        return np.einsum('kt,mtr->mkr', D, F)

    def field(self, X, Y, t, T, S):
        # drawdown (n samples, n cells) on the grid at time t (days), uncorrected
        x = np.asarray(X, dtype=float).ravel()
        y = np.asarray(Y, dtype=float).ravel()
        T = np.atleast_1d(np.asarray(T, dtype=float))
        S = np.atleast_1d(np.asarray(S, dtype=float))
        # every source's rate changes before t, as times since the change
        all_tau = np.concatenate([t - s_['t_on'] for s_ in self.sources])
        taus = np.unique(np.round(all_tau[all_tau > 0], 9))
        out = np.zeros((T.size, x.size), dtype=np.float32)
        if taus.size == 0:
            return out
        D = np.zeros((len(self.sources), taus.size))
        for k, s_ in enumerate(self.sources):
            tau = np.round(t - s_['t_on'], 9)
            on = tau > 0
            D[k] = np.bincount(np.searchsorted(taus, tau[on]), weights=s_['dq'][on], minlength=taus.size)
        # distances from the bore radius to the furthest cell from any source
        cx = np.array([x.min(), x.max()])
        cy = np.array([y.min(), y.max()])
        far = max(math.hypot(max(abs(cx - s_['x'])), max(abs(cy - s_['y']))) for s_ in self.sources)
        lnr = np.linspace(math.log(self.rw), math.log(max(far, self.rw * 10) * 1.001), N_RADII)
        step = lnr[1] - lnr[0]
        # where each cell falls in each source's profile
        pos = []
        for s_ in self.sources:
            f = (np.log(np.maximum(np.hypot(x - s_['x'], y - s_['y']), self.rw)) - lnr[0]) / step
            i0 = np.clip(np.floor(f).astype(np.int32), 0, N_RADII - 2)
            pos.append((i0, (f - i0).astype(np.float32)))
        per_sample = len(self.sources) * N_RADII + taus.size * N_RADII + x.size
        chunk = max(1, min(T.size, int(MAX_CHUNK_VALUES // per_sample)))
        for k0 in range(0, T.size, chunk):
            P = self._profiles(T[k0:k0 + chunk], S[k0:k0 + chunk], taus, D, lnr).astype(np.float32)
            acc = out[k0:k0 + chunk]
            for k, (i0, w) in enumerate(pos):
                Pk = P[:, k, :]
                acc += Pk[:, i0] * (1.0 - w) + Pk[:, i0 + 1] * w
        return out

    def maps(self, X, Y, t, p_lo, p_hi, central=INPUT):
        # three maps: dict(low, central, high) each shaped like X, NaN outside the boundaries,
        # plus the share of samples that dewater each cell (Jacob correction only)
        X = np.asarray(X, dtype=float)
        size = float(np.ptp(X) + np.ptp(Y))
        self.prepare(float(t), size)
        base, dry0 = self.correct(self.field(X, Y, t, [self.T0], [self.S0])[0].astype(float))
        out = dict(central=base, low=None, high=None, p50=None, dry=dry0, dry_fraction=None)
        if self.uncertain:
            stack, dry = self.correct(self.field(X, Y, t, self.T, self.S))
            lo, mid, hi = np.percentile(stack, [p_lo, 50.0, p_hi], axis=0)
            out.update(low=lo, high=hi, p50=mid, dry_fraction=None if dry is None else dry.mean(axis=0))
            if central == P50:
                out['central'] = mid
        mask = ~self.inside(X.ravel(), np.asarray(Y, dtype=float).ravel())
        for k in ('central', 'low', 'high', 'p50', 'dry_fraction'):
            if out[k] is not None:
                v = np.asarray(out[k], dtype=float).ravel()
                v = np.where(mask, np.nan, v)
                out[k] = v.reshape(X.shape)
        if out['dry'] is not None:
            out['dry'] = np.asarray(out['dry']).reshape(X.shape) & ~mask.reshape(X.shape)
        return out


# %% grids and lines
def nice_step(x):
    # 1, 2, 2.5 or 5 times a power of ten, at or below x
    if x <= 0:
        return 1.0
    p = 10.0 ** math.floor(math.log10(x))
    return max(m * p for m in (1, 2, 2.5, 5) if m * p <= x * 1.0001)


def make_grid(xmin, xmax, ymin, ymax, n_long):
    # cell centres covering the box, with about n_long cells along the longer side
    step = nice_step(max(xmax - xmin, ymax - ymin) / max(int(n_long), 2))
    x0, x1 = math.floor(xmin / step) * step, math.ceil(xmax / step) * step
    y0, y1 = math.floor(ymin / step) * step, math.ceil(ymax / step) * step
    xc = np.arange(x0 + step / 2, x1, step)
    yc = np.arange(y0 + step / 2, y1, step)
    if xc.size * yc.size > MAX_CELLS:
        raise ModelError(f'The map would have {xc.size * yc.size:,} cells. Use fewer cells or a smaller extent '
                         f'(at most {MAX_CELLS:,}).')
    X, Y = np.meshgrid(xc, yc)
    return xc, yc, X, Y, step


def auto_padding(T, S, t, bores_span, diffusivity_high=None):
    # a margin around the bores: 1.5 times the radius of influence sqrt(2.25 T t / S) for the input T and S
    # at time t, or 1.25 times that for the high percentile of the diffusivity T/S when there is uncertainty
    # (so the high percentile map is not cut off), at least 10% of the spread of the bores and 200 m
    r0 = 1.5 * float(theis.radius_of_influence(T, S, t))
    if diffusivity_high is not None:
        r0 = max(r0, 1.25 * float(np.sqrt(2.25 * diffusivity_high * t)))
    return max(r0, 0.1 * bores_span, 200.0)


def transect(x0, y0, x1, y1, n=301):
    # points along a straight line and the distance along it (m)
    f = np.linspace(0.0, 1.0, int(n))
    x = x0 + f * (x1 - x0)
    y = y0 + f * (y1 - y0)
    return x, y, f * math.hypot(x1 - x0, y1 - y0)


def bores_near_transect(bores, x0, y0, x1, y1, tol):
    # bores within tol (m) of the line between the ends: (name, distance along the line)
    L = math.hypot(x1 - x0, y1 - y0)
    if L <= 0:
        return []
    dx, dy = (x1 - x0) / L, (y1 - y0) / L
    out = []
    for b in bores:
        a = (b['x'] - x0) * dx + (b['y'] - y0) * dy
        off = abs(-(b['x'] - x0) * dy + (b['y'] - y0) * dx)
        if 0 <= a <= L and off <= tol:
            out.append((b['name'], a))
    return out


def crossings(lines, x0, y0, x1, y1):
    # where the section crosses each boundary: (name, kind, distance along the line in m)
    L = math.hypot(x1 - x0, y1 - y0)
    out = []
    for line in lines:
        d0, d1 = line.side(x0, y0), line.side(x1, y1)
        if d0 * d1 < 0:
            out.append((line.name, line.kind, L * d0 / (d0 - d1)))
    return out


def realisation_limit(n_cells):
    return max(1, int(MAX_MAP_VALUES // max(1, n_cells)))
