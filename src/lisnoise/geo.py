"""Distances on the Earth's surface"""

import numpy as np

EARTH_RADIUS_M = 6_371_008.8    # the mean radius of the Earth, in metres


def distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres between points given in degrees (haversine formula).

    Works on single numbers and on whole numpy arrays or pandas columns alike.
    """
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = phi2 - phi1
    dlam = np.radians(lon2) - np.radians(lon1)
    h = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * EARTH_RADIUS_M * np.arcsin(np.sqrt(h))