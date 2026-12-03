# the Theis (1935) solution with superposition in time, and the Jacob (1944) correction
#
# s(r, t) = Q / (4 pi T) W(u),  u = r² S / (4 T t),  W(u) = E1(u), the exponential integral
#
# W is evaluated from a table of ln W against ln u, built once with scipy's exp1 and interpolated
# linearly (ln W is close to linear in ln u at both ends, so this is accurate everywhere). Below the
# table, W(u) = -gamma - ln u (error below 1e-12); above u = 60, W(u) < 1e-28 and is set to 0.
# The table agrees with exp1 to better than 5e-6 relative for u up to 60 (see the tests)

import numpy as np
from scipy.special import exp1

EULER = 0.5772156649015329
_U_LO, _U_HI = 1.0e-12, 60.0
_LNU = np.linspace(np.log(_U_LO), np.log(_U_HI), 60001)
_LNW = np.log(exp1(np.exp(_LNU)))


def well_function(u):
    # W(u) for u > 0, any shape
    u = np.asarray(u, dtype=float)
    lnu = np.log(np.maximum(u, 1e-300))
    w = np.exp(np.interp(lnu, _LNU, _LNW))
    w = np.where(lnu > _LNU[-1], 0.0, w)
    return np.where(lnu < _LNU[0], -EULER - lnu, w)


def well_function_exact(u):
    return exp1(np.asarray(u, dtype=float))


def drawdown(r, t, t_on, dq, T, S):
    # drawdown at distance r and time t from one bore, summed over its rate changes
    # r and t broadcast together; T and S scalars or arrays that broadcast with them.
    # t_on: times the rate changes (days), dq: the changes (m³/d)
    r = np.asarray(r, dtype=float)
    t = np.asarray(t, dtype=float)
    r2S_4T = r * r * np.asarray(S, dtype=float) / (4.0 * np.asarray(T, dtype=float))
    total = 0.0
    for tk, q in zip(t_on, dq):
        tau = t - tk
        pos = tau > 0
        u = r2S_4T / np.where(pos, tau, 1.0)
        total = total + np.where(pos, q * well_function(u), 0.0)
    return total / (4.0 * np.pi * np.asarray(T, dtype=float))


def jacob(s, b):
    # Jacob (1944): the drawdown s calculated for a confined aquifer, corrected for the thinning of
    # an unconfined aquifer of saturated thickness b:  s' = b (1 - sqrt(1 - 2 s / b)).
    # The calculated s is the 'corrected' drawdown of the usual form s = s' - s'^2 / (2 b).
    # Where s >= b / 2 the aquifer is dewatered: the result is b and the cell is flagged.
    # returns (corrected drawdown, dewatered flag)
    s = np.asarray(s, dtype=float)
    ratio = 2.0 * s / b
    dry = ratio >= 1.0
    out = b * (1.0 - np.sqrt(np.clip(1.0 - ratio, 0.0, None)))
    out = np.where(dry, b, out)
    return np.where(np.isnan(s), np.nan, out), dry & ~np.isnan(s)


def radius_of_influence(T, S, t):
    # Cooper and Jacob radius where the straight-line drawdown reaches zero, sqrt(2.25 T t / S)
    return np.sqrt(2.25 * T * t / S)


def negligible_radius(T, S, t, u_max=25.0):
    # distance beyond which W(u) < W(u_max) (about 5e-13 for 25) at time t
    return np.sqrt(4.0 * u_max * T * t / S)
