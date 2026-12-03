# unit choices. Factors convert to metres, days and cubic metres

# pumping rates are built from a volume unit and a time unit, so any pairing works (L/s, ML/yr, m³/d ...)
VOLUME = {
    'L': 1.0e-3,
    'kL': 1.0,
    'm³': 1.0,
    'ML': 1.0e3,
    'GL': 1.0e6,
    'US gal': 3.785411784e-3,
    'ft³': 0.028316846592,
    'acre-ft': 1233.48183754752,
}
RATE_TIME = {'s': 1.0 / 86400.0, 'min': 1.0 / 1440.0, 'h': 1.0 / 24.0, 'd': 1.0, 'yr': 365.25}

# elapsed time: schedules, time series and map times
TIME = {'minutes': 1.0 / 1440.0, 'hours': 1.0 / 24.0, 'days': 1.0, 'years': 365.25}

LENGTH = {'m': 1.0, 'km': 1000.0, 'ft': 0.3048}
CONDUCTIVITY = {'m/d': 1.0, 'm/s': 86400.0, 'ft/d': 0.3048}
TRANSMISSIVITY = {'m²/d': 1.0, 'm²/s': 86400.0, 'ft²/d': 0.09290304}
SPECIFIC_STORAGE = {'1/m': 1.0, '1/ft': 1.0 / 0.3048}
DRAWDOWN = {'m': 1.0, 'cm': 0.01, 'ft': 0.3048}

DAYS_PER_YEAR = 365.25


def rate_factor(volume, time):
    # multiply a rate in volume/time by this to get m³/d
    return VOLUME[volume] / RATE_TIME[time]


def rate_label(volume, time):
    return f'{volume}/{time}'
