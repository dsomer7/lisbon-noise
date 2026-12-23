"""Engine power from an aircraft's motion: Doc 29 Volume 2, Appendix B, with the ANP coefficients."""

from dataclasses import dataclass

import numpy as np

from lisnoise.anp import Aircraft, read_table

CUTBACK_FT = 1500  # above the runway: where we switch from take-off to climb thrust (ANP's ICAO_A)
LANDING_WEIGHT = 0.9  # of the maximum landing weight: Doc 29's and ANP's assumption for approaches
HOT_RATINGS = {"MaxTakeoff": "MaxTkoffHiTemp", "MaxClimb": "MaxClimbHiTemp"}  # engines weaken in hot air
CLEAN_SPEED = 1.35  # our assumption: flaps fully in at this many times the landing speed


@dataclass(frozen=True)
class Air:
    """The day's air, and how it changes with altitude (feet above the sea): equations B-2 to B-8."""
    temperature_c: float  # at the airport
    qnh_hpa: float
    elevation_ft: float  # of the airport

    def theta(self, altitude_ft):
        """Absolute temperature, relative to 15 °C."""
        fahrenheit = self.temperature_c * 9 / 5 + 32 - 0.003566 * (altitude_ft - self.elevation_ft)
        return (459.67 + fahrenheit) / 518.67

    def delta(self, altitude_ft):
        """Pressure, relative to 1013.25 hPa."""
        return ((self.qnh_hpa / 1013.25) ** (1 / 5.256) - 0.003566 * altitude_ft / 518.67) ** 5.256

    def sigma(self, altitude_ft):
        """Density, relative to 1.225 kg/m³."""
        return self.delta(altitude_ft) / self.theta(altitude_ft)

    def pressure_altitude(self, altitude_ft):
        """The altitude (ft) with this pressure in the standard atmosphere."""
        return 518.67 / 0.003566 * (1 - self.delta(altitude_ft) ** (1 / 5.256))

    def celsius(self, altitude_ft):
        return self.theta(altitude_ft) * 288.15 - 273.15


def coefficients(table: str, acft_id: str, column: str, value: str):
    """One row of a performance table, or None if the aircraft doesn't have it."""
    rows = read_table(table)
    rows = rows[(rows["ACFT_ID"] == acft_id) & (rows[column] == value)]
    return None if rows.empty else rows.iloc[0]


def rated_thrust(aircraft: Aircraft, rating: str, cas_kt, altitude_ft, air: Air):
    """Thrust per engine at a rating ("MaxTakeoff", "MaxClimb", "IdleApproach"), or None if unknown.

    In lb, divided by delta: "corrected net thrust". Jets: equations B-9 and B-10, the smaller of the
    two. Propellers: B-12.
    """
    def jet_thrust(name):
        jet = coefficients("Jet_engine_coefficients", aircraft.acft_id, "Thrust Rating", name)
        if jet is None:
            return None
        h = air.pressure_altitude(altitude_ft)
        return (jet["E"] + jet["F"] * cas_kt + jet["Ga"] * h + jet["Gb"] * h**2
                + jet["H"] * air.celsius(altitude_ft))

    thrust, hot_thrust = jet_thrust(rating), jet_thrust(HOT_RATINGS.get(rating))
    if thrust is not None:
        return thrust if hot_thrust is None else np.minimum(thrust, hot_thrust)
    propeller = coefficients("Propeller_engine_coefficients", aircraft.acft_id, "Thrust Rating", rating)
    if propeller is not None:
        tas_kt = cas_kt / np.sqrt(air.sigma(altitude_ft))
        return (326 * propeller["Propeller Efficiency"] * propeller["Installed Net Propulsive Power (hp)"]
                / tas_kt / air.delta(altitude_ft))
    return None


def drag_over_lift(aircraft: Aircraft, cas_kt, weight_lb: float):
    """R, how hard the air holds the aircraft back, as a fraction of its weight. Our own rule.

    ANP gives R for each flap setting, but nobody tells us the flaps. So: the landing flaps' R at the
    landing speed, the clean aircraft's at 1.35 times that speed, and a straight line in between.
    """
    flaps = read_table("Aerodynamic_coefficients")
    flaps = flaps[flaps["ACFT_ID"] == aircraft.acft_id]
    approach = flaps[flaps["Op Type"] == "A"]
    landing = approach.loc[approach["R"].idxmax()]
    landing_kt = landing["D"] * np.sqrt(weight_lb)  # equation B-75
    return np.interp(cas_kt / landing_kt, [1.0, CLEAN_SPEED], [landing["R"], flaps["R"].min()])


def approach_thrust(aircraft: Aircraft, cas_kt, altitude_ft, gradient, acceleration, bank_deg, air: Air):
    """The thrust that makes the aircraft move the way it did: the balance of forces, B-41.

    `gradient` is height gained per metre travelled (negative going down), `acceleration` is in g.
    Never less than idle.
    """
    weight = LANDING_WEIGHT * aircraft.max_landing_weight_lb
    climb = np.arctan(gradient)
    needed = (drag_over_lift(aircraft, cas_kt, weight) * np.cos(climb) / np.cos(np.radians(bank_deg))
              + np.sin(climb) + acceleration)
    thrust = weight / air.delta(altitude_ft) / aircraft.engines * needed
    idle = rated_thrust(aircraft, "IdleApproach", cas_kt, altitude_ft, air)
    return np.maximum(thrust, 1.0 if idle is None else np.maximum(idle, 1.0))


def departure_thrust(aircraft: Aircraft, cas_kt, altitude_ft, air: Air):
    """Full take-off thrust up to the cutback height, full climb thrust above it."""
    takeoff = rated_thrust(aircraft, "MaxTakeoff", cas_kt, altitude_ft, air)
    climb = rated_thrust(aircraft, "MaxClimb", cas_kt, altitude_ft, air)
    return np.where(altitude_ft - air.elevation_ft < CUTBACK_FT, takeoff, climb)


def as_npd_power(aircraft: Aircraft, thrust_lb):
    """The thrust in the unit of the aircraft's noise curves: lb, or % of the maximum static thrust."""
    if aircraft.power_unit.startswith("CNT (%"):
        return 100 * thrust_lb / aircraft.static_thrust_lb
    return thrust_lb
