"""
Aircraft Weight & Balance, Propulsion & Mission Performance Sizing Module.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from aero_solver import AeroResult
from atmosphere import G0, standard_atmosphere
from geometry import AircraftDesign


@dataclass
class MissionReport:
    empty_mass_kg: float
    fuel_mass_kg: float
    payload_mass_kg: float
    mtow_kg: float
    wing_loading_n_m2: float
    thrust_to_weight_sl: float
    stall_speed_sl_m_s: float
    takeoff_dist_m: float
    rate_of_climb_sl_m_s: float
    breguet_range_km: float
    breguet_endurance_hr: float
    cruise_thrust_margin_pct: float


def evaluate_mission(
    design: AircraftDesign,
    aero: AeroResult,
    fuse_volume_m3: float,
    total_swet_m2: float,
) -> MissionReport:
    """
    Estimate structural weight, usable fuel volume, takeoff distance,
    sea-level climb rate, and Breguet range/endurance from live CAD + Aero.
    """
    ar = design.main_wing.aspect_ratio
    s_ref = design.s_ref_m2

    # Empirical preliminary empty-weight buildup from wetted area & wing AR
    empty_mass = 15.5 * total_swet_m2 + 18.0 * s_ref * ((ar / 8.0) ** 0.35) + 0.032 * design.max_thrust_sl_n
    # Usable fuel volume (18% of fuselage internal volume + wing box volume) @ 804 kg/m3 Jet-A
    wing_box_vol = 0.045 * s_ref * design.mac_m * design.main_wing.thickness_to_chord * 6.0
    fuel_mass = (0.045 * fuse_volume_m3 + 0.55 * wing_box_vol) * 804.0
    fuel_mass = max(fuel_mass, 250.0)

    mtow = empty_mass + fuel_mass + design.payload_mass_kg
    weight_sl = mtow * G0
    zero_fuel_mass = empty_mass + design.payload_mass_kg

    atm_sl = standard_atmosphere(0.0)
    atm_cr = standard_atmosphere(aero.altitude_m)

    cl_max_to = aero.cl_max_section * 1.15  # Clean + modest takeoff flap increment
    v_stall = math.sqrt((2.0 * weight_sl) / (atm_sl.density_kg_m3 * s_ref * cl_max_to))
    v_to = 1.2 * v_stall

    # Takeoff ground roll estimate: s_g ~ V_to^2 / (2 * a_avg)
    thrust_sl = design.max_thrust_sl_n
    drag_to = 0.5 * atm_sl.density_kg_m3 * ((0.7 * v_to) ** 2) * s_ref * (aero.cd_parasite + 0.03)
    accel_avg = max((thrust_sl - drag_to - 0.025 * weight_sl) / mtow, 0.5)
    takeoff_dist = (v_to ** 2) / (2.0 * accel_avg) * 1.25

    # Sea-level rate of climb at 1.3 * V_stall
    v_roc = 1.3 * v_stall
    q_roc = 0.5 * atm_sl.density_kg_m3 * (v_roc ** 2)
    cl_roc = weight_sl / (q_roc * s_ref)
    cd_roc = aero.cd_parasite + (cl_roc ** 2) / (math.pi * ar * aero.span_efficiency_e)
    roc_sl = ((thrust_sl * 0.92 - q_roc * s_ref * cd_roc) * v_roc) / weight_sl

    # Cruise performance at current AeroResult Mach & Altitude
    v_cruise = max(aero.mach * atm_cr.speed_of_sound_m_s, 30.0)
    sigma = atm_cr.density_kg_m3 / atm_sl.density_kg_m3
    thrust_avail_cr = thrust_sl * (sigma ** 0.7) * (1.0 - 0.15 * min(aero.mach, 1.2))
    q_cr = 0.5 * atm_cr.density_kg_m3 * (v_cruise ** 2)
    drag_cr = q_cr * s_ref * aero.cd_total
    thrust_margin_pct = ((thrust_avail_cr - drag_cr) / max(drag_cr, 1.0)) * 100.0

    w_ratio = mtow / max(zero_fuel_mass, 1.0)
    range_m = (v_cruise / (G0 * design.tsfc_kg_per_n_s)) * aero.l_over_d * math.log(w_ratio)
    endurance_s = (1.0 / (G0 * design.tsfc_kg_per_n_s)) * aero.l_over_d * math.log(w_ratio)

    return MissionReport(
        empty_mass_kg=empty_mass,
        fuel_mass_kg=fuel_mass,
        payload_mass_kg=design.payload_mass_kg,
        mtow_kg=mtow,
        wing_loading_n_m2=weight_sl / s_ref,
        thrust_to_weight_sl=thrust_sl / weight_sl,
        stall_speed_sl_m_s=v_stall,
        takeoff_dist_m=takeoff_dist,
        rate_of_climb_sl_m_s=roc_sl,
        breguet_range_km=range_m / 1000.0,
        breguet_endurance_hr=endurance_s / 3600.0,
        cruise_thrust_margin_pct=thrust_margin_pct,
    )