"""
3D Vortex Lattice Method (VLM), Raymer Drag Buildup, Strip Stall Separation,
Control Surface Deflections / Trim, Airflow Streamlines & Stability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from atmosphere import standard_atmosphere
from geometry import (
    AircraftDesign,
    SurfaceMesh,
    build_aircraft_meshes,
    naca4_camber_slope,
)


@dataclass
class VLMPanels:
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    M: np.ndarray
    normals: np.ndarray
    chord_dirs: np.ndarray
    surface_id: np.ndarray   # 0 = MainWing, 1 = HTail
    is_elevator: np.ndarray  # True on trailing-edge panels of HTail
    is_aileron: np.ndarray   # True on outboard TE panels of MainWing
    y_mid: np.ndarray
    chord_local: np.ndarray
    panel_area: np.ndarray
    corners: np.ndarray


def build_vlm_panels(design: AircraftDesign) -> VLMPanels:
    """Discretize Main Wing and Horizontal Tail into 3D horseshoe vortex panels."""
    A_list, B_list, C_list, M_list, N_list, CD_list = [], [], [], [], [], []
    sid_list, elev_list, ail_list, y_list, ch_list, area_list, corner_list = [], [], [], [], [], [], []

    for sid, spec in enumerate((design.main_wing, design.h_tail)):
        ns, nc = spec.n_span_panels, spec.n_chord_panels
        semi_span = 0.5 * spec.span_m
        tan_sweep = math.tan(math.radians(spec.sweep_qc_deg))
        tan_dih = math.tan(math.radians(spec.dihedral_deg))

        for side in (1, -1):
            eta = np.linspace(0.0, 1.0, ns + 1)
            xi = np.linspace(0.0, 1.0, nc + 1)

            for j in range(ns):
                e0, e1 = (eta[j + 1], eta[j]) if side == -1 else (eta[j], eta[j + 1])
                e_mid = 0.5 * (e0 + e1)

                def station(e_val: float) -> Tuple[float, float, float, float, float]:
                    c = spec.root_chord_m + (spec.tip_chord_m - spec.root_chord_m) * e_val
                    y_pos = side * e_val * semi_span
                    x_qc = spec.x_le_root_m + 0.25 * spec.root_chord_m + abs(y_pos) * tan_sweep
                    return x_qc - 0.25 * c, y_pos, spec.z_le_root_m + abs(y_pos) * tan_dih, c, math.radians(
                        spec.root_incidence_deg + spec.tip_twist_deg * e_val
                    )

                x_le0, y0, z_le0, c0, tw0 = station(e0)
                x_le1, y1, z_le1, c1, tw1 = station(e1)
                c_mid, tw_mid, dy = 0.5 * (c0 + c1), 0.5 * (tw0 + tw1), abs(y1 - y0)

                for i in range(nc):
                    x0n, x1n = xi[i], xi[i + 1]
                    x_col_n = x0n + 0.75 * (x1n - x0n)
                    x_bnd_n = x0n + 0.25 * (x1n - x0n)

                    def pt(x_le: float, y: float, z_le: float, c: float, tw: float, xn: float) -> np.ndarray:
                        dx = (xn - 0.25) * c
                        return np.array([x_le + 0.25 * c + dx * math.cos(tw), y, z_le - dx * math.sin(tw)])

                    p00 = pt(x_le0, y0, z_le0, c0, tw0, x0n)
                    p01 = pt(x_le1, y1, z_le1, c1, tw1, x0n)
                    p10 = pt(x_le0, y0, z_le0, c0, tw0, x1n)
                    p11 = pt(x_le1, y1, z_le1, c1, tw1, x1n)

                    a_pt = pt(x_le0, y0, z_le0, c0, tw0, x_bnd_n)
                    b_pt = pt(x_le1, y1, z_le1, c1, tw1, x_bnd_n)
                    c_pt = 0.5 * (pt(x_le0, y0, z_le0, c0, tw0, x_col_n) + pt(x_le1, y1, z_le1, c1, tw1, x_col_n))
                    m_pt = 0.5 * (a_pt + b_pt)

                    n_vec = np.cross(p11 - p00, p01 - p10)
                    n_vec = n_vec / max(float(np.linalg.norm(n_vec)), 1e-12)
                    if n_vec[2] < 0.0:
                        n_vec = -n_vec

                    slope = float(naca4_camber_slope(spec.airfoil, np.array([x_col_n]))[0])
                    chord_dir = np.array([math.cos(tw_mid), 0.0, -math.sin(tw_mid)])
                    n_cambered = n_vec - slope * chord_dir
                    n_cambered /= max(float(np.linalg.norm(n_cambered)), 1e-12)

                    is_te = (i == nc - 1)
                    A_list.append(a_pt)
                    B_list.append(b_pt)
                    C_list.append(c_pt)
                    M_list.append(m_pt)
                    N_list.append(n_cambered)
                    CD_list.append(chord_dir)
                    sid_list.append(sid)
                    elev_list.append(sid == 1 and is_te)
                    ail_list.append(sid == 0 and is_te and (e_mid >= 0.55))
                    y_list.append(0.5 * (y0 + y1))
                    ch_list.append(c_mid / nc)
                    area_list.append(dy * (c_mid / nc))
                    corner_list.append(np.array([p00, p01, p11, p10]))

    return VLMPanels(
        A=np.array(A_list), B=np.array(B_list), C=np.array(C_list), M=np.array(M_list),
        normals=np.array(N_list), chord_dirs=np.array(CD_list),
        surface_id=np.array(sid_list), is_elevator=np.array(elev_list, dtype=bool),
        is_aileron=np.array(ail_list, dtype=bool), y_mid=np.array(y_list),
        chord_local=np.array(ch_list), panel_area=np.array(area_list), corners=np.array(corner_list),
    )


def biot_savart_horseshoe(
    targets: np.ndarray, A: np.ndarray, B: np.ndarray, include_bound: bool = True, rc: float = 1e-5
) -> np.ndarray:
    """Vectorized Biot-Savart induced velocity matrix for unit-strength horseshoe vortices."""
    r1 = targets[:, None, :] - A[None, :, :]
    r2 = targets[:, None, :] - B[None, :, :]
    r0 = (B - A)[None, :, :]
    r1_norm = np.linalg.norm(r1, axis=-1, keepdims=True)
    r2_norm = np.linalg.norm(r2, axis=-1, keepdims=True)
    V = np.zeros_like(r1)

    if include_bound:
        c12 = np.cross(r1, r2)
        c12_sq = np.sum(c12 ** 2, axis=-1, keepdims=True) + rc ** 2
        dot_term = np.sum(r0 * (r1 / np.maximum(r1_norm, rc) - r2 / np.maximum(r2_norm, rc)), axis=-1, keepdims=True)
        V += (c12 / c12_sq) * dot_term

    ux = np.array([1.0, 0.0, 0.0])[None, None, :]
    c2x = np.cross(ux, r2)
    V += (c2x / (np.sum(c2x ** 2, axis=-1, keepdims=True) + rc ** 2)) * (1.0 + r2[..., 0:1] / np.maximum(r2_norm, rc))
    c1x = np.cross(ux, r1)
    V -= (c1x / (np.sum(c1x ** 2, axis=-1, keepdims=True) + rc ** 2)) * (1.0 + r1[..., 0:1] / np.maximum(r1_norm, rc))
    return V / (4.0 * math.pi)


@dataclass
class AeroResult:
    alpha_deg: float
    mach: float
    altitude_m: float
    elevator_deg: float
    cl: float
    cd_total: float
    cd_induced: float
    cd_parasite: float
    cd_wave: float
    cd_separation: float
    l_over_d: float
    cm_cg: float
    cl_roll: float
    span_efficiency_e: float
    drag_divergence_mach: float
    reynolds_wing: float
    cl_max_section: float
    stalled_span_pct: float
    stall_warning: bool
    component_cd0: Dict[str, float]
    spanwise_y: np.ndarray
    spanwise_cl: np.ndarray
    panel_delta_cp: np.ndarray
    gamma: np.ndarray


def mixed_cf(re_num: float, mach: float, lam_frac: float = 0.15) -> float:
    re_t = max(re_num, 1e4)
    cf_turb = 0.455 / ((math.log10(re_t) ** 2.58) * ((1.0 + 0.144 * mach ** 2) ** 0.65))
    cf_lam = 1.328 / math.sqrt(max(re_num, 1e3))
    return lam_frac * cf_lam + (1.0 - lam_frac) * cf_turb


def compute_parasite_drag(
    design: AircraftDesign, meshes: List[SurfaceMesh], mach: float, altitude_m: float
) -> Tuple[float, Dict[str, float], float]:
    atm = standard_atmosphere(altitude_m)
    v_inf = max(mach * atm.speed_of_sound_m_s, 1.0)
    s_ref = design.s_ref_m2

    swet_fuse = meshes[0].wetted_area_m2
    swet_wing = meshes[1].wetted_area_m2 + meshes[2].wetted_area_m2
    swet_htail = meshes[3].wetted_area_m2 + meshes[4].wetted_area_m2
    swet_vtail = meshes[5].wetted_area_m2
    swet_nac = sum(m.wetted_area_m2 for m in meshes[6:])

    breakdown: Dict[str, float] = {}
    re_fuse = (atm.density_kg_m3 * v_inf * design.fuselage.length_m) / atm.dynamic_viscosity_pa_s
    fr = design.fuselage.fineness_ratio
    ff_fuse = 1.0 + 60.0 / (fr ** 3) + fr / 400.0
    breakdown["Fuselage"] = (mixed_cf(re_fuse, mach, 0.05) * ff_fuse * swet_fuse) / s_ref

    re_wing = (atm.density_kg_m3 * v_inf * design.mac_m) / atm.dynamic_viscosity_pa_s
    tc_w = design.main_wing.thickness_to_chord
    cos_sw = math.cos(math.radians(design.main_wing.sweep_qc_deg))
    ff_wing = max((1.0 + 2.0 * tc_w + 100.0 * (tc_w ** 4)) * (1.34 * (mach ** 0.18) * (cos_sw ** 0.28)), 1.05)
    breakdown["MainWing"] = (mixed_cf(re_wing, mach, 0.20) * ff_wing * design.main_wing.interference_q * swet_wing) / s_ref

    re_ht = (atm.density_kg_m3 * v_inf * design.h_tail.mac_m) / atm.dynamic_viscosity_pa_s
    tc_ht = design.h_tail.thickness_to_chord
    ff_ht = 1.0 + 2.0 * tc_ht + 100.0 * (tc_ht ** 4)
    breakdown["HorizontalTail"] = (mixed_cf(re_ht, mach, 0.15) * ff_ht * design.h_tail.interference_q * swet_htail) / s_ref

    re_vt = (atm.density_kg_m3 * v_inf * design.v_tail.mac_m) / atm.dynamic_viscosity_pa_s
    tc_vt = design.v_tail.thickness_to_chord
    ff_vt = 1.0 + 2.0 * tc_vt + 100.0 * (tc_vt ** 4)
    breakdown["VerticalTail"] = (mixed_cf(re_vt, mach, 0.15) * ff_vt * design.v_tail.interference_q * swet_vtail) / s_ref

    if swet_nac > 0.0 and design.nacelles:
        nac = design.nacelles[0]
        re_nac = (atm.density_kg_m3 * v_inf * nac.length_m) / atm.dynamic_viscosity_pa_s
        fr_nac = nac.length_m / (2.0 * nac.max_radius_m)
        ff_nac = 1.0 + 0.35 / max(fr_nac, 0.5)
        breakdown["Nacelles"] = (mixed_cf(re_nac, mach, 0.05) * ff_nac * nac.interference_q * swet_nac) / s_ref

    breakdown["Excrescence"] = 0.04 * sum(breakdown.values())
    return sum(breakdown.values()), breakdown, re_wing


class AeroSolver:
    """Combines 3D VLM + Raymer Drag Buildup + Strip Stall + Trim + Streamlines."""

    def __init__(self, design: AircraftDesign):
        self.design = design
        self.meshes = build_aircraft_meshes(design)
        self.panels = build_vlm_panels(design)
        self._V_col = biot_savart_horseshoe(self.panels.C, self.panels.A, self.panels.B, include_bound=True)
        self._V_wake = biot_savart_horseshoe(self.panels.M, self.panels.A, self.panels.B, include_bound=False)
        self._AIC = np.einsum("ijk,ik->ij", self._V_col, self.panels.normals)

    def _effective_normals(self, elevator_deg: float, aileron_deg: float) -> np.ndarray:
        normals = self.panels.normals.copy()
        if abs(elevator_deg) > 1e-6:
            # Positive elevator down (+delta_e) pitches nose down (increases tail lift)
            de = math.tan(math.radians(elevator_deg))
            mask = self.panels.is_elevator
            normals[mask] -= de * self.panels.chord_dirs[mask]
        if abs(aileron_deg) > 1e-6:
            da = math.tan(math.radians(aileron_deg))
            mask = self.panels.is_aileron
            signs = np.sign(self.panels.y_mid[mask])[:, None]
            normals[mask] -= (da * signs) * self.panels.chord_dirs[mask]
        norms = np.linalg.norm(normals, axis=-1, keepdims=True)
        return normals / np.maximum(norms, 1e-12)

    def analyze(
        self,
        alpha_deg: float,
        mach: float,
        altitude_m: float,
        elevator_deg: float = 0.0,
        aileron_deg: float = 0.0,
    ) -> AeroResult:
        atm = standard_atmosphere(altitude_m)
        v_inf = max(mach * atm.speed_of_sound_m_s, 1.0)
        beta = math.sqrt(max(1.0 - (min(mach, 0.85) * math.cos(math.radians(self.design.main_wing.sweep_qc_deg))) ** 2, 0.20))

        a_rad = math.radians(alpha_deg)
        u_inf = np.array([math.cos(a_rad), 0.0, math.sin(a_rad)])
        v_vec = v_inf * u_inf

        eff_normals = self._effective_normals(elevator_deg, aileron_deg)
        gamma = np.linalg.solve(self._AIC, -(eff_normals @ v_vec)) / beta
        v_local = v_vec[None, :] + np.einsum("ijk,j->ik", self._V_wake, gamma)
        forces = atm.density_kg_m3 * gamma[:, None] * np.cross(v_local, self.panels.B - self.panels.A)

        e_lift = np.array([-math.sin(a_rad), 0.0, math.cos(a_rad)])
        panel_lift = forces @ e_lift
        panel_drag_i = forces @ u_inf

        q_inf = 0.5 * atm.density_kg_m3 * (v_inf ** 2)
        s_ref = self.design.s_ref_m2

        # Strip-wise stall & viscous separation check on Main Wing
        cd0, breakdown, re_wing = compute_parasite_drag(self.design, self.meshes, mach, altitude_m)
        tc = self.design.main_wing.thickness_to_chord
        cl_max_sec = min(max(1.15 + 2.8 * tc + 0.06 * math.log10(max(re_wing / 1e6, 0.1)), 1.10), 1.75)

        mw_mask = self.panels.surface_id == 0
        unique_y = np.unique(np.round(self.panels.y_mid[mw_mask], 5))
        span_cl = np.zeros_like(unique_y)
        stalled_strips = 0
        lift_reduction = 0.0
        cd_sep = 0.0

        for idx, yk in enumerate(unique_y):
            m = mw_mask & (np.abs(self.panels.y_mid - yk) < 1e-4)
            strip_area = max(float(np.sum(self.panels.panel_area[m])), 1e-6)
            cl_raw = float(np.sum(panel_lift[m])) / (q_inf * strip_area)
            if abs(cl_raw) > cl_max_sec:
                stalled_strips += 1
                excess = abs(cl_raw) - cl_max_sec
                # Post-stall lift roll-off + separation drag penalty
                cl_eff = math.copysign(cl_max_sec - 0.35 * excess, cl_raw)
                lift_reduction += (cl_raw - cl_eff) * strip_area
                cd_sep += 0.28 * (excess ** 2) * (strip_area / s_ref)
                span_cl[idx] = cl_eff
            else:
                span_cl[idx] = cl_raw

        stalled_pct = 100.0 * stalled_strips / max(len(unique_y), 1)
        cl = float(np.sum(panel_lift) / (q_inf * s_ref)) - (lift_reduction / s_ref)
        cd_i = float(max(0.0, np.sum(panel_drag_i) / (q_inf * s_ref)))

        r_cg = np.array([self.design.cg_x_m, 0.0, self.design.cg_z_m])
        moments = np.cross(self.panels.M - r_cg[None, :], forces)
        cm_cg = float(np.sum(moments[:, 1])) / (q_inf * s_ref * self.design.mac_m)
        cl_roll = float(np.sum(moments[:, 0])) / (q_inf * s_ref * self.design.span_m)

        ar = self.design.main_wing.aspect_ratio
        span_eff = min(max((cl ** 2) / (math.pi * ar * cd_i) if cd_i > 1e-6 else 1.0, 0.3), 1.05)

        cos_sw = math.cos(math.radians(self.design.main_wing.sweep_qc_deg))
        m_dd = self.design.airfoil_tech_factor / cos_sw - tc / (cos_sw ** 2) - abs(cl) / (10.0 * (cos_sw ** 3))
        cd_wave = 20.0 * ((mach - m_dd) ** 4) if mach > m_dd else 0.0

        cd_total = cd0 + cd_i + cd_wave + cd_sep
        l_over_d = cl / max(cd_total, 1e-6)

        return AeroResult(
            alpha_deg=alpha_deg, mach=mach, altitude_m=altitude_m, elevator_deg=elevator_deg,
            cl=cl, cd_total=cd_total, cd_induced=cd_i, cd_parasite=cd0, cd_wave=cd_wave,
            cd_separation=cd_sep, l_over_d=l_over_d, cm_cg=cm_cg, cl_roll=cl_roll,
            span_efficiency_e=span_eff, drag_divergence_mach=m_dd, reynolds_wing=re_wing,
            cl_max_section=cl_max_sec, stalled_span_pct=stalled_pct,
            stall_warning=(stalled_strips > 0), component_cd0=breakdown,
            spanwise_y=unique_y, spanwise_cl=span_cl,
            panel_delta_cp=(2.0 * gamma) / (v_inf * np.maximum(self.panels.chord_local, 1e-6)),
            gamma=gamma,
        )

    def find_trim_elevator(self, alpha_deg: float, mach: float, altitude_m: float) -> float:
        """Solve for elevator deflection [deg] that trims CM_cg = 0."""
        r0 = self.analyze(alpha_deg, mach, altitude_m, elevator_deg=0.0)
        r5 = self.analyze(alpha_deg, mach, altitude_m, elevator_deg=5.0)
        cm_de = (r5.cm_cg - r0.cm_cg) / 5.0
        if abs(cm_de) < 1e-6:
            return 0.0
        return float(np.clip(-r0.cm_cg / cm_de, -25.0, 25.0))

    def compute_streamlines(
        self, alpha_deg: float, mach: float, altitude_m: float,
        elevator_deg: float = 0.0, n_lines: int = 14, n_steps: int = 34, step_len: float = 0.40,
    ) -> np.ndarray:
        """Integrate 3D airflow streamlines around the aircraft using RK2."""
        atm = standard_atmosphere(altitude_m)
        v_inf = max(mach * atm.speed_of_sound_m_s, 1.0)
        res = self.analyze(alpha_deg, mach, altitude_m, elevator_deg=elevator_deg)
        a_rad = math.radians(alpha_deg)
        v_vec = v_inf * np.array([math.cos(a_rad), 0.0, math.sin(a_rad)])

        half_span = 0.5 * self.design.main_wing.span_m
        y_seeds = np.linspace(-0.98 * half_span, 0.98 * half_span, n_lines)
        tan_sw = math.tan(math.radians(self.design.main_wing.sweep_qc_deg))
        tan_dih = math.tan(math.radians(self.design.main_wing.dihedral_deg))

        pts = np.zeros((n_lines, 3))
        for i, y_val in enumerate(y_seeds):
            pts[i, 0] = self.design.main_wing.x_le_root_m + abs(y_val) * tan_sw - 1.8
            pts[i, 1] = y_val
            pts[i, 2] = self.design.main_wing.z_le_root_m + abs(y_val) * tan_dih + 0.12

        paths = np.zeros((n_lines, n_steps + 1, 3))
        paths[:, 0, :] = pts
        dt = step_len / v_inf

        def vel_field(p: np.ndarray) -> np.ndarray:
            v_bs = biot_savart_horseshoe(p, self.panels.A, self.panels.B, include_bound=True, rc=0.12)
            return v_vec[None, :] + np.einsum("ijk,j->ik", v_bs, res.gamma)

        for k in range(n_steps):
            v1 = vel_field(pts)
            v2 = vel_field(pts + 0.5 * dt * v1)
            pts = pts + dt * v2
            paths[:, k + 1, :] = pts
        return paths

    def longitudinal_stability(self, mach: float, altitude_m: float) -> Dict[str, float]:
        r1 = self.analyze(0.0, mach, altitude_m)
        r2 = self.analyze(4.0, mach, altitude_m)
        da = math.radians(4.0)
        static_margin = -(r2.cm_cg - r1.cm_cg) / max(r2.cl - r1.cl, 1e-6)
        return {
            "cl_alpha_per_rad": (r2.cl - r1.cl) / da,
            "cm_alpha_per_rad": (r2.cm_cg - r1.cm_cg) / da,
            "static_margin_mac": static_margin,
            "neutral_point_x_m": self.design.cg_x_m + static_margin * self.design.mac_m,
            "is_statically_stable": static_margin > 0.0,
        }