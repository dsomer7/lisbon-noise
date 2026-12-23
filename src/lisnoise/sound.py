"""Sound in numbers: decibels, adding them, A-weighting, and the level of a whole event."""

import numpy as np 


P_REF = 20e-6   # Pa: the reference pressure of 0 db, about the quietest sound a young ear can hear


def level(p_rms):
    """Sound pressure level (dB) of an RMS pressure in pascals."""
    return 20 * np.log10(p_rms / P_REF)


def pressure(level_db):
    """RMS pressure (Pa) of a sound pressure level in dB."""
    return P_REF * 10 ** (level_db / 20)


def add_levels(levels, axis=None):
    """The decibel sum: add the energies (10^(L/10)), then go back to decibels,"""
    return 10 * np.log10(np.sum(10 ** (np.asarray(levels) / 10), axis=axis))


# The 24 one-third-octave bands of Doc 29's spectral classes: nominal centre frenquencies, Hz.
BANDS = np.array([
    50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630,
    800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000,
])


# Doc 29 Volume 2, Table D-1: the atmospheric absorption the ANP data are normalised to, dB per 100 m.
ABSORPTION_DB_PER_100M = np.array([
    0.033, 0.033, 0.033, 0.066, 0.066, 0.098, 0.131, 0.131, 0.197, 0.230, 0.295, 0.361,
    0.459, 0.590, 0.754, 0.983, 1.311, 1.705, 2.295, 3.115, 3.607, 5.246, 7.213, 9.836,
])


SPECTRUM_DISTANCE_M = 1000 * 0.3048  # Doc 29's spectra are given at 1000 ft


def _response_a(f):
    """The A_weighting filter's response (IEC 61672-1), before it's normalised at 1 kHz."""
    f2 = np.asarray(f, dtype=float) ** 2
    return 12194**2 * f2**2 / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194**2))


def a_weighting(f):
    """The A-weighting in dB at frequency f (Hz): how much less loud the ear finds it than 1 kHz."""
    return 20 * np.log10(_response_a(f) / _response_a(1000))


def a_level(spectrum, axis=-1):
    """The A-weighted level of a spectrum given in the 24 bands: weight each band, then add them."""
    return add_levels(np.asarray(spectrum) + a_weighting(BANDS), axis=axis)


def spectrum_at(spectrum, distance_m):
    """A spectrum given at 1000 ft, moved to other distances: spherical spreading plus absorption.
    
    Doc 29 Volume 2, equations D-1 and D-2. 'distance_m' can be a number or an array: the result
    then has one row per disntance and one column per band.
    """
    d = np.asarray(distance_m, dtype=float)[..., np.newaxis]    # a column, so it broadcasts against the bands
    alpha = ABSORPTION_DB_PER_100M / 100    # dB per metre
    at_source = spectrum + alpha * SPECTRUM_DISTANCE_M  # undo the absorption over first 1000 ft
    return at_source - 20 * np.log10(d / SPECTRUM_DISTANCE_M) - alpha * d


def sound_exposure_level(levels, dt):
    """SEL: a level time history sampled every dt seconds, as the level of 1 second with the same energy."""
    return 10 * np.log10(np.sum(10 ** (np.asarray(levels) / 10)) * dt)