"""Distances on the Earth's surface"""

import numpy as np
from pyproj import Transformer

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


def local_transformer(lat0: float, lon0: float) -> Transformer:
    """Converts longitude and latitude to metres east and north of (lat0, lon0).
    
    An azimuthal equidistant projection centred there: distances and directions from the centre are exact, and within 30km nothing else is off by more than a few centimetres.
    """
    local = f"+proj=aeqd +lat_0={lat0} +lon_0={lon0} +datum=WGS84 +units=m"
    return Transformer.from_crs("EPSG:4326", local, always_xy=True)    