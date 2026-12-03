# uncertainty in T and S
#
# each value is given as a median and either a low and high value (at chosen percentiles) or a
# factor (low = median / f, high = median x f), or held fixed. The distribution is log-normal on
# each side of the median (a split log-normal), so an asymmetric range is honoured exactly:
#   ln X = ln m + sigma_lo z  (z < 0),   ln m + sigma_hi z  (z >= 0),  z standard normal,
# with sigma chosen so that the low and high values sit at the chosen percentiles.
#
# samples: Latin hypercube in (z_T, z_S) (McKay et al. 1979). T and S are independent unless a
# correlation is set, which is applied to the normal scores (a Gaussian copula)

import numpy as np
from scipy.stats import norm, qmc

FIXED = 'Fixed'
RANGE = 'Median with low and high values'
FACTOR = 'Median with a factor (× and ÷)'
MODES = [FIXED, RANGE, FACTOR]


class UncertaintyError(ValueError):
    pass


def spec(mode, median, low=None, high=None, factor=None, name='value'):
    # validated description of one parameter: dict(mode, median, low, high)
    if not (np.isfinite(median) and median > 0):
        raise UncertaintyError(f'The {name} must be greater than zero.')
    if mode == FIXED:
        return dict(mode=FIXED, median=float(median), low=float(median), high=float(median))
    if mode == FACTOR:
        if factor is None or not (factor > 1):
            raise UncertaintyError(f'The factor for {name} must be greater than 1.')
        return dict(mode=FACTOR, median=float(median), low=float(median) / factor, high=float(median) * factor,
                    factor=float(factor))
    if mode == RANGE:
        if low is None or high is None or not (0 < low < median < high):
            raise UncertaintyError(f'For {name}, the low value must be below the median and the high value above it '
                                   '(and all greater than zero).')
        return dict(mode=RANGE, median=float(median), low=float(low), high=float(high))
    raise UncertaintyError(f'Unknown uncertainty option {mode}.')


def sigmas(p, p_lo, p_hi):
    # (sigma below the median, sigma above) of ln X
    if p['mode'] == FIXED:
        return 0.0, 0.0
    z_lo, z_hi = norm.ppf(p_lo / 100.0), norm.ppf(p_hi / 100.0)
    return np.log(p['median'] / p['low']) / -z_lo, np.log(p['high'] / p['median']) / z_hi


def from_scores(p, z, p_lo, p_hi):
    s_lo, s_hi = sigmas(p, p_lo, p_hi)
    z = np.asarray(z, dtype=float)
    return p['median'] * np.exp(np.where(z < 0, s_lo * z, s_hi * z))


def quantile(p, q, p_lo, p_hi):
    # the value at percentile q (0 to 100)
    return float(from_scores(p, norm.ppf(q / 100.0), p_lo, p_hi))


def check_percentiles(p_lo, p_hi):
    if not (0 < p_lo < 50 < p_hi < 100):
        raise UncertaintyError('The low percentile must be between 0 and 50 and the high percentile between 50 and 100.')


def sample(pT, pS, n, p_lo, p_hi, rho=0.0, seed=1, s_max=1.0):
    # n samples of (T, S). Returns (T, S, notes)
    check_percentiles(p_lo, p_hi)
    if not -0.99 <= rho <= 0.99:
        raise UncertaintyError('The correlation must be between -0.99 and 0.99.')
    n = int(n)
    u = qmc.LatinHypercube(d=2, seed=seed).random(n)
    u = np.clip(u, 1e-12, 1 - 1e-12)
    z = norm.ppf(u)
    zT = z[:, 0]
    zS = rho * z[:, 0] + np.sqrt(1.0 - rho * rho) * z[:, 1]
    T = from_scores(pT, zT, p_lo, p_hi)
    S = from_scores(pS, zS, p_lo, p_hi)
    notes = []
    over = S > s_max
    if over.any():
        S = np.minimum(S, s_max)
        notes.append(f'{int(over.sum())} of {n} samples of S were above {s_max:g} and were set to {s_max:g}.')
    return T, S, notes


def is_uncertain(pT, pS):
    return pT['mode'] != FIXED or pS['mode'] != FIXED
