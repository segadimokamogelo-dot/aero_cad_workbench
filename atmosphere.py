"""
1976 U.S. Standard Atmosphere Model & Physical Constants.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

G0 = 9.80665
R_EARTH = 6_371_000.0
R_AIR = 287.05287
GAMMA_AIR = 1.4


@dataclass(frozen=True)
class AtmosphereState:
    altitude_m: float
    temperature_k: float
    pressure_pa: float
    density_kg_m3: float
    speed_of_sound_m_s: float
    dynamic_viscosity_pa_s: float


def standard_atmosphere(altitude_m: float) -> AtmosphereState:
    """1976 U.S. Standard Atmosphere (0 - 86 km geometric altitude)."""
    layers = (
        (0.0,     288.15, -0.0065, 101325.0),
        (11000.0, 216.65,  0.0,     22632.06),
        (20000.0, 216.65,  0.0010,  5474.889),
        (32000.0, 228.65,  0.0028,   868.0187),
        (47000.0, 270.65,  0.0,      110.9063),
        (51000.0, 270.65, -0.0028,    66.93887),
        (71000.0, 214.65, -0.0020,     3.956420),
    )
    z = max(0.0, float(altitude_m))
    h = (R_EARTH * z) / (R_EARTH + z)
    layer = layers[0]
    for cand in layers:
        if h >= cand[0]:
            layer = cand
        else:
            break
    h0, t0, lapse, p0 = layer
    dh = min(h, 84852.0) - h0
    t = t0 + lapse * dh
    if abs(lapse) < 1e-12:
        p = p0 * math.exp(-G0 * dh / (R_AIR * t0))
    else:
        p = p0 * (t / t0) ** (-G0 / (R_AIR * lapse))
    rho = p / (R_AIR * t)
    a = math.sqrt(GAMMA_AIR * R_AIR * t)
    mu = 1.458e-6 * (t ** 1.5) / (t + 110.4)
    return AtmosphereState(z, t, p, rho, a, mu)