"""
Interactive 3D CAD, Freeform Shape Sculptor, Airflow Streamlines, Control Trim,
Mission Sizing & Main Menu Workbench UI.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from aero_solver import AeroSolver
from geometry import (
    AircraftDesign,
    compute_fuselage_volume_m3,
    export_stl,
    load_design_json,
    save_design_json,
)
from mission import evaluate_mission


def find_logo_path() -> Optional[Path]:
    """Locate a Getzcotz logo file next to the script or in the working directory."""
    candidates = [
        "getzcotz-logo-animation.gif",
        "getzcotz-logo-animation (1).jpg",
        "getzcotz_logo.png",
        "getzcotz_logo.jpg",
        "logo.png",
        "logo.jpg",
    ]
    for folder in (Path(__file__).resolve().parent, Path.cwd()):
        for name in candidates:
            candidate = folder / name
            if candidate.is_file():
                return candidate
    return None


def show_splash_screen(duration_s: float = 2.5) -> None:
    """Display a startup splash screen with the Getzcotz logo before launching."""
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    logo_path = find_logo_path()
    fig = plt.figure(figsize=(5.5, 5.5))
    fig.patch.set_facecolor("#1e0342")
    try:
        fig.canvas.manager.set_window_title("AeroCAD Workbench — Starting...")
    except Exception:
        pass

    ax = fig.add_axes([0.12, 0.22, 0.76, 0.68])
    ax.set_facecolor("#1e0342")
    ax.axis("off")

    if logo_path is not None:
        ax.imshow(mpimg.imread(str(logo_path)))
    else:
        ax.text(
            0.5, 0.5, "GETZCOTZ\nAeroCAD",
            ha="center", va="center", color="#f8fafc",
            fontsize=24, fontweight="bold", transform=ax.transAxes,
        )

    fig.text(0.5, 0.13, "AeroCAD Workbench", ha="center", va="center", color="#f8fafc", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.065, "Developed with Getzcotz  |  Click or wait to launch...", ha="center", va="center", color="#cbd5e1", fontsize=9.5)

    closed = [False]

    def close_splash(_event=None) -> None:
        if not closed[0]:
            closed[0] = True
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", close_splash)
    fig.canvas.mpl_connect("key_press_event", close_splash)
    timer = fig.canvas.new_timer(interval=int(duration_s * 1000))
    timer.single_shot = True
    timer.add_callback(close_splash)
    timer.start()
    plt.show()


def launch_interactive_workbench(design: AircraftDesign) -> None:
    """Launch an uncluttered 3D aircraft CAD & Aero Workbench with a Main Menu."""
    from matplotlib import cm
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    base_design = copy.deepcopy(design)

    fig = plt.figure(figsize=(15.5, 9.2))
    fig.patch.set_facecolor("#0f172a")
    try:
        fig.canvas.manager.set_window_title(f"AeroCAD Workbench — {design.name}")
    except Exception:
        pass

    # Main 3D CAD Viewport + Optional Right-Hand Aero Charts
    ax3d = fig.add_axes([0.04, 0.08, 0.92, 0.82], projection="3d")
    ax_cl = fig.add_axes([0.62, 0.71, 0.35, 0.21])
    ax_polar = fig.add_axes([0.62, 0.46, 0.35, 0.19])
    ax_cd = fig.add_axes([0.62, 0.23, 0.35, 0.17])
    chart_axes = (ax_cl, ax_polar, ax_cd)

    # Top-Left Main Menu Button & HUD
    ax_menu_btn = fig.add_axes([0.02, 0.93, 0.11, 0.045])
    btn_menu = Button(ax_menu_btn, "Main Menu", color="#2563eb", hovercolor="#3b82f6")
    btn_menu.label.set_color("#ffffff")
    btn_menu.label.set_fontweight("bold")

    hud_text = fig.text(0.145, 0.945, "", color="#f8fafc", fontsize=10.0, fontweight="bold", family="monospace")
    status_text = fig.text(0.02, 0.015, "Click 'Main Menu' to sculpt body, wings, airflow, trim & mission sizing.", color="#94a3b8", fontsize=9.0, family="monospace")

    # Menu Category Buttons (visible when menu_open == True)
    menu_bar_axes: List[plt.Axes] = []
    ax_tab_body    = fig.add_axes([0.02, 0.87, 0.11, 0.040])
    ax_tab_wing    = fig.add_axes([0.14, 0.87, 0.10, 0.040])
    ax_tab_aero    = fig.add_axes([0.25, 0.87, 0.11, 0.040])
    ax_tab_mission = fig.add_axes([0.37, 0.87, 0.11, 0.040])
    ax_tab_save    = fig.add_axes([0.50, 0.87, 0.08, 0.040])
    ax_tab_load    = fig.add_axes([0.59, 0.87, 0.08, 0.040])
    ax_tab_export  = fig.add_axes([0.68, 0.87, 0.09, 0.040])
    ax_tab_reset   = fig.add_axes([0.78, 0.87, 0.07, 0.040])
    menu_bar_axes.extend([
        ax_tab_body, ax_tab_wing, ax_tab_aero, ax_tab_mission,
        ax_tab_save, ax_tab_load, ax_tab_export, ax_tab_reset,
    ])

    btn_tab_body    = Button(ax_tab_body,    "Body & Shape", color="#1e293b", hovercolor="#334155")
    btn_tab_wing    = Button(ax_tab_wing,    "Wing & Tail",  color="#1e293b", hovercolor="#334155")
    btn_tab_aero    = Button(ax_tab_aero,    "Flight & Trim",color="#1e293b", hovercolor="#334155")
    btn_tab_mission = Button(ax_tab_mission, "Mission",      color="#1e293b", hovercolor="#334155")
    btn_tab_save    = Button(ax_tab_save,    "Save JSON",    color="#0369a1", hovercolor="#0284c7")
    btn_tab_load    = Button(ax_tab_load,    "Load JSON",    color="#0369a1", hovercolor="#0284c7")
    btn_tab_export  = Button(ax_tab_export,  "Export STL",   color="#0f766e", hovercolor="#14b8a6")
    btn_tab_reset   = Button(ax_tab_reset,   "Reset",        color="#7f1d1d", hovercolor="#991b1b")
    for b in (btn_tab_body, btn_tab_wing, btn_tab_aero, btn_tab_mission, btn_tab_save, btn_tab_load, btn_tab_export, btn_tab_reset):
        b.label.set_color("#f8fafc")
        b.label.set_fontsize(8.5)

    tab_axes: Dict[str, List[plt.Axes]] = {"body": [], "wing": [], "aero": [], "mission": []}
    scolor = "#1e293b"

    def make_slider(tab: str, rect: List[float], label: str, vmin: float, vmax: float, vinit: float, vstep: float, col: str) -> Slider:
        ax_s = fig.add_axes(rect, facecolor=scolor)
        sl = Slider(ax_s, label, vmin, vmax, valinit=vinit, valstep=vstep, color=col)
        sl.label.set_color("#e2e8f0")
        sl.label.set_fontsize(8.2)
        sl.valtext.set_color("#e2e8f0")
        sl.valtext.set_fontsize(8.2)
        tab_axes[tab].append(ax_s)
        return sl

    # --- Tab 1: Body & Freeform Shape Sculptor ---
    s_flen   = make_slider("body", [0.09, 0.16, 0.25, 0.022], "Length (m)",    6.0, 28.0, design.fuselage.length_m, 0.2, "#a78bfa")
    s_fwid   = make_slider("body", [0.09, 0.12, 0.25, 0.022], "Width (m)",     0.8,  5.0, design.fuselage.max_width_m, 0.05, "#a78bfa")
    s_fhei   = make_slider("body", [0.09, 0.08, 0.25, 0.022], "Height (m)",    0.8,  5.0, design.fuselage.max_height_m, 0.05, "#a78bfa")
    s_fshape = make_slider("body", [0.43, 0.16, 0.22, 0.022], "Shape (n)",     1.2,  5.0, design.fuselage.superellipse_n, 0.1, "#c084fc")
    s_fnose  = make_slider("body", [0.43, 0.12, 0.22, 0.022], "Nose Frac",    0.10, 0.45, design.fuselage.nose_fraction, 0.02, "#c084fc")
    s_fup    = make_slider("body", [0.43, 0.08, 0.22, 0.022], "Upsweep (m)",   0.0,  0.9, design.fuselage.tail_upsweep_m, 0.02, "#c084fc")
    s_fhump  = make_slider("body", [0.74, 0.16, 0.21, 0.022], "Canopy Hump",  -0.1,  0.6, design.fuselage.cockpit_hump_m, 0.02, "#e879f9")
    s_fwaist = make_slider("body", [0.74, 0.12, 0.21, 0.022], "Mid Waist",     0.6,  1.6, design.fuselage.mid_waist_factor, 0.05, "#e879f9")

    # --- Tab 2: Wing & Tail Designer ---
    s_span   = make_slider("wing", [0.10, 0.16, 0.32, 0.022], "Wing Span (m)",  6.0, 26.0, design.main_wing.span_m, 0.2, "#34d399")
    s_chord  = make_slider("wing", [0.10, 0.12, 0.32, 0.022], "Root Chord (m)", 1.0,  5.0, design.main_wing.root_chord_m, 0.05, "#34d399")
    s_taper  = make_slider("wing", [0.10, 0.08, 0.32, 0.022], "Taper Ratio",   0.20, 1.00, design.main_wing.taper_ratio, 0.05, "#34d399")
    s_sweep  = make_slider("wing", [0.56, 0.16, 0.32, 0.022], "Sweep (deg)",  -15.0, 45.0, design.main_wing.sweep_qc_deg, 1.0, "#2dd4bf")
    s_dih    = make_slider("wing", [0.56, 0.12, 0.32, 0.022], "Dihedral (deg)",-6.0, 10.0, design.main_wing.dihedral_deg, 0.5, "#2dd4bf")
    s_wx     = make_slider("wing", [0.56, 0.08, 0.32, 0.022], "Wing X-Pos (m)", 2.0, 12.0, design.main_wing.x_le_root_m, 0.2, "#2dd4bf")

    # --- Tab 3: Flight Test, Trim & Aero Controls ---
    s_alpha = make_slider("aero", [0.10, 0.16, 0.28, 0.022], "AoA (deg)",     -6.0, 20.0, 4.0, 0.5, "#38bdf8")
    s_mach  = make_slider("aero", [0.10, 0.12, 0.28, 0.022], "Mach",           0.15, 0.88, 0.72, 0.02, "#38bdf8")
    s_alt   = make_slider("aero", [0.10, 0.08, 0.28, 0.022], "Alt (km)",        0.0, 15.0, 10.0, 0.5, "#38bdf8")
    s_elev  = make_slider("aero", [0.47, 0.16, 0.24, 0.022], "Elevator (deg)",-20.0, 20.0, 0.0, 0.5, "#60a5fa")

    ax_btn_trim   = fig.add_axes([0.47, 0.09, 0.10, 0.045])
    ax_btn_flow   = fig.add_axes([0.59, 0.09, 0.11, 0.045])
    ax_btn_cp     = fig.add_axes([0.72, 0.09, 0.11, 0.045])
    ax_btn_charts = fig.add_axes([0.85, 0.09, 0.11, 0.045])
    tab_axes["aero"].extend([ax_btn_trim, ax_btn_flow, ax_btn_cp, ax_btn_charts])

    btn_trim   = Button(ax_btn_trim,   "Auto-Trim",    color="#0f766e", hovercolor="#14b8a6")
    btn_flow   = Button(ax_btn_flow,   "Airflow: ON",  color="#0284c7", hovercolor="#0ea5e9")
    btn_cp     = Button(ax_btn_cp,     "Cp Map: ON",   color="#7c3aed", hovercolor="#8b5cf6")
    btn_charts = Button(ax_btn_charts, "Charts: OFF",  color="#334155", hovercolor="#475569")
    for b in (btn_trim, btn_flow, btn_cp, btn_charts):
        b.label.set_color("#ffffff")
        b.label.set_fontsize(8.8)

    # --- Tab 4: Mission & Sizing Readout Panel ---
    ax_mission_panel = fig.add_axes([0.04, 0.07, 0.92, 0.13], facecolor="#1e293b")
    ax_mission_panel.set_xticks([])
    ax_mission_panel.set_yticks([])
    mission_text = ax_mission_panel.text(0.02, 0.50, "", color="#f8fafc", fontsize=10.0, va="center", family="monospace")
    tab_axes["mission"].append(ax_mission_panel)

    state = {
        "menu_open": False,
        "active_tab": "body",
        "show_charts": False,
        "show_flow": True,
        "show_cp": True,
        "geom_key": None,
        "polar_key": None,
        "solver": None,
        "polar_cd": None,
        "polar_cl": None,
    }

    def sync_visibility() -> None:
        menu_on = state["menu_open"]
        charts_on = state["show_charts"]
        btn_menu.label.set_text("Close Menu" if menu_on else "Main Menu")

        for ax in menu_bar_axes:
            ax.set_visible(menu_on)

        for tab_name, axes_list in tab_axes.items():
            vis = menu_on and (state["active_tab"] == tab_name)
            for ax in axes_list:
                ax.set_visible(vis)

        for ax in chart_axes:
            ax.set_visible(charts_on)

        bottom = 0.22 if menu_on else 0.07
        top = 0.85 if menu_on else 0.90
        width = 0.56 if charts_on else 0.92
        ax3d.set_position([0.03, bottom, width, top - bottom])

        tab_btns = {"body": btn_tab_body, "wing": btn_tab_wing, "aero": btn_tab_aero, "mission": btn_tab_mission}
        for name, btn in tab_btns.items():
            btn.ax.set_facecolor("#2563eb" if (menu_on and state["active_tab"] == name) else "#1e293b")
        fig.canvas.draw_idle()

    def apply_sliders_to_design() -> None:
        design.fuselage.length_m = float(s_flen.val)
        design.fuselage.max_width_m = float(s_fwid.val)
        design.fuselage.max_height_m = float(s_fhei.val)
        design.fuselage.superellipse_n = float(s_fshape.val)
        design.fuselage.nose_fraction = float(s_fnose.val)
        design.fuselage.tail_upsweep_m = float(s_fup.val)
        design.fuselage.cockpit_hump_m = float(s_fhump.val)
        design.fuselage.mid_waist_factor = float(s_fwaist.val)

        L = design.fuselage.length_m
        design.h_tail.x_le_root_m = 0.85 * L
        design.h_tail.z_le_root_m = design.fuselage.tail_upsweep_m + 0.18
        design.v_tail.x_le_root_m = 0.81 * L
        design.v_tail.z_le_root_m = design.fuselage.tail_upsweep_m + 0.08
        for nac in design.nacelles:
            nac.x_le_m = 0.66 * L
            nac.y_offset_m = 0.5 * design.fuselage.max_width_m + nac.max_radius_m * 0.82

        design.main_wing.span_m = float(s_span.val)
        design.main_wing.root_chord_m = float(s_chord.val)
        design.main_wing.tip_chord_m = design.main_wing.root_chord_m * float(s_taper.val)
        design.main_wing.sweep_qc_deg = float(s_sweep.val)
        design.main_wing.dihedral_deg = float(s_dih.val)
        design.main_wing.x_le_root_m = min(float(s_wx.val), 0.72 * L)
        design.cg_x_m = design.main_wing.x_le_root_m + 0.82 * design.main_wing.mac_m

    def update(_val=None) -> None:
        apply_sliders_to_design()
        L = design.fuselage.length_m

        geom_key = (
            round(L, 2), round(design.fuselage.max_width_m, 2), round(design.fuselage.max_height_m, 2),
            round(design.fuselage.superellipse_n, 2), round(design.fuselage.nose_fraction, 2),
            round(design.fuselage.tail_upsweep_m, 2), round(design.fuselage.cockpit_hump_m, 2),
            round(design.fuselage.mid_waist_factor, 2), round(design.main_wing.span_m, 2),
            round(design.main_wing.root_chord_m, 2), round(design.main_wing.tip_chord_m, 2),
            round(design.main_wing.sweep_qc_deg, 1), round(design.main_wing.dihedral_deg, 1),
            round(design.main_wing.x_le_root_m, 2),
        )
        if geom_key != state["geom_key"] or state["solver"] is None:
            state["solver"] = AeroSolver(design)
            state["geom_key"] = geom_key
            state["polar_key"] = None

        solver: AeroSolver = state["solver"]
        alpha, mach, alt_m, elev = float(s_alpha.val), float(s_mach.val), float(s_alt.val) * 1000.0, float(s_elev.val)
        res = solver.analyze(alpha, mach, alt_m, elevator_deg=elev)
        stab = solver.longitudinal_stability(mach, alt_m)
        fuse_vol = compute_fuselage_volume_m3(solver.meshes[0])
        swet_total = sum(m.wetted_area_m2 for m in solver.meshes)
        mis = evaluate_mission(design, res, fuse_vol, swet_total)

        if state["show_charts"]:
            polar_key = (geom_key, round(mach, 2), round(alt_m, 0), round(elev, 1))
            if polar_key != state["polar_key"]:
                p_res = [solver.analyze(float(a), mach, alt_m, elevator_deg=elev) for a in np.linspace(-4.0, 18.0, 15)]
                state["polar_cd"] = [r.cd_total * 1e4 for r in p_res]
                state["polar_cl"] = [r.cl for r in p_res]
                state["polar_key"] = polar_key

        ax3d.cla()
        ax3d.set_facecolor("#0f172a")
        colors = ["#64748b", "#38bdf8", "#38bdf8", "#818cf8", "#818cf8", "#a78bfa", "#f59e0b", "#f59e0b"]
        for idx, (m, col) in enumerate(zip(solver.meshes, colors)):
            if state["show_cp"] and idx in (1, 2):
                continue
            ax3d.plot_surface(m.X, m.Y, m.Z, color=col, edgecolor="#0f172a", linewidth=0.15, alpha=0.90)

        if state["show_cp"]:
            mw_mask = solver.panels.surface_id == 0
            mw_cp = res.panel_delta_cp[mw_mask]
            cp_max = max(float(np.percentile(np.abs(mw_cp), 95)), 0.25)
            norm_vals = np.clip((mw_cp + 0.1 * cp_max) / (1.1 * cp_max), 0.0, 1.0)
            poly = Poly3DCollection(
                solver.panels.corners[mw_mask],
                facecolors=cm.turbo(norm_vals),
                edgecolors="#0f172a", linewidths=0.25, alpha=0.95,
            )
            ax3d.add_collection3d(poly)

        if state["show_flow"]:
            paths = solver.compute_streamlines(alpha, mach, alt_m, elevator_deg=elev)
            for idx in range(paths.shape[0]):
                is_tip = idx in (0, paths.shape[0] - 1)
                ax3d.plot(
                    paths[idx, :, 0], paths[idx, :, 1], paths[idx, :, 2],
                    color="#fbbf24" if is_tip else "#22d3ee",
                    linewidth=1.5 if is_tip else 1.0,
                    alpha=0.90 if is_tip else 0.65,
                )

        half = max(L, design.main_wing.span_m) * 0.55
        cx = 0.5 * L
        ax3d.set_xlim(cx - half, cx + half)
        ax3d.set_ylim(-half, half)
        ax3d.set_zlim(-half * 0.55, half * 0.55)
        ax3d.tick_params(colors="#94a3b8", labelsize=8)

        stall_tag = f" | STALL {res.stalled_span_pct:.0f}%!" if res.stall_warning else ""
        hud_text.set_text(
            f"{design.name} | CL={res.cl:.3f} | CD={res.cd_total:.5f} | L/D={res.l_over_d:.2f} | "
            f"CM={res.cm_cg:+.3f} | SM={stab['static_margin_mac']*100:.1f}% | Vol={fuse_vol:.1f}m3{stall_tag}"
        )

        mission_text.set_text(
            f"WEIGHTS   : MTOW = {mis.mtow_kg:,.0f} kg  |  Empty = {mis.empty_mass_kg:,.0f} kg  |  "
            f"Fuel = {mis.fuel_mass_kg:,.0f} kg  |  Payload = {mis.payload_mass_kg:,.0f} kg\n"
            f"AIRFRAME  : S_ref = {design.s_ref_m2:.2f} m2  |  AR = {design.main_wing.aspect_ratio:.2f}  |  "
            f"W/S = {mis.wing_loading_n_m2:,.0f} N/m2  |  T/W = {mis.thrust_to_weight_sl:.3f}  |  Swet = {swet_total:.1f} m2\n"
            f"MISSION   : Range = {mis.breguet_range_km:,.0f} km  |  Endurance = {mis.breguet_endurance_hr:.2f} hr  |  "
            f"V_stall = {mis.stall_speed_sl_m_s:.1f} m/s  |  Takeoff = {mis.takeoff_dist_m:,.0f} m  |  "
            f"RoC = {mis.rate_of_climb_sl_m_s:.1f} m/s  |  Margin = {mis.cruise_thrust_margin_pct:+.1f}%"
        )

        if state["show_charts"]:
            ax_cl.cla()
            ax_cl.set_facecolor("#1e293b")
            ax_cl.plot(res.spanwise_y, res.spanwise_cl, color="#38bdf8", lw=2.0, marker="o", ms=2.5)
            ax_cl.axhline(res.cl_max_section, color="#f43f5e", ls="--", lw=1.2, label="Cl_max")
            ax_cl.fill_between(res.spanwise_y, 0.0, res.spanwise_cl, color="#38bdf8", alpha=0.18)
            ax_cl.set_title(f"Spanwise Lift (e = {res.span_efficiency_e:.3f})", color="#f8fafc", fontsize=9.5)
            ax_cl.set_ylabel("Section Cl", color="#cbd5e1", fontsize=8)
            ax_cl.grid(True, color="#334155", alpha=0.6)
            ax_cl.tick_params(colors="#cbd5e1", labelsize=7.5)

            ax_polar.cla()
            ax_polar.set_facecolor("#1e293b")
            ax_polar.plot(state["polar_cd"], state["polar_cl"], color="#34d399", lw=2.0)
            ax_polar.scatter([res.cd_total * 1e4], [res.cl], color="#fbbf24", s=90, marker="*", zorder=5)
            ax_polar.set_title("Drag Polar (CL vs. Total Drag Counts)", color="#f8fafc", fontsize=9.5)
            ax_polar.set_xlabel("CD [counts x 1e4]", color="#cbd5e1", fontsize=8)
            ax_polar.set_ylabel("CL", color="#cbd5e1", fontsize=8)
            ax_polar.grid(True, color="#334155", alpha=0.6)
            ax_polar.tick_params(colors="#cbd5e1", labelsize=7.5)

            ax_cd.cla()
            ax_cd.set_facecolor("#1e293b")
            labels = list(res.component_cd0.keys()) + ["Induced", "Wave", "Sep"]
            vals = [v * 1e4 for v in res.component_cd0.values()] + [
                res.cd_induced * 1e4, res.cd_wave * 1e4, res.cd_separation * 1e4
            ]
            ax_cd.barh(labels, vals, color=["#64748b"] * len(res.component_cd0) + ["#38bdf8", "#f43f5e", "#fb923c"])
            ax_cd.set_title("Drag Breakdown [counts = CD x 10,000]", color="#f8fafc", fontsize=9.5)
            ax_cd.grid(True, axis="x", color="#334155", alpha=0.6)
            ax_cd.tick_params(colors="#cbd5e1", labelsize=7.5)

        fig.canvas.draw_idle()

    def set_sliders_from_design(d: AircraftDesign) -> None:
        s_flen.set_val(d.fuselage.length_m)
        s_fwid.set_val(d.fuselage.max_width_m)
        s_fhei.set_val(d.fuselage.max_height_m)
        s_fshape.set_val(d.fuselage.superellipse_n)
        s_fnose.set_val(d.fuselage.nose_fraction)
        s_fup.set_val(d.fuselage.tail_upsweep_m)
        s_fhump.set_val(d.fuselage.cockpit_hump_m)
        s_fwaist.set_val(d.fuselage.mid_waist_factor)
        s_span.set_val(d.main_wing.span_m)
        s_chord.set_val(d.main_wing.root_chord_m)
        s_taper.set_val(d.main_wing.taper_ratio)
        s_sweep.set_val(d.main_wing.sweep_qc_deg)
        s_dih.set_val(d.main_wing.dihedral_deg)
        s_wx.set_val(d.main_wing.x_le_root_m)

    # Callbacks
    def on_menu(_event) -> None:
        state["menu_open"] = not state["menu_open"]
        sync_visibility()

    def switch_tab(tab: str) -> None:
        state["menu_open"] = True
        state["active_tab"] = tab
        sync_visibility()

    def on_auto_trim(_event) -> None:
        if state["solver"] is not None:
            de_trim = state["solver"].find_trim_elevator(float(s_alpha.val), float(s_mach.val), float(s_alt.val) * 1000.0)
            s_elev.set_val(round(de_trim * 2.0) / 2.0)
            status_text.set_text(f"Auto-Trimmed elevator to {de_trim:+.2f} deg (CM_cg -> 0)")

    def on_toggle_flow(_event) -> None:
        state["show_flow"] = not state["show_flow"]
        btn_flow.label.set_text("Airflow: ON" if state["show_flow"] else "Airflow: OFF")
        update()

    def on_toggle_cp(_event) -> None:
        state["show_cp"] = not state["show_cp"]
        btn_cp.label.set_text("Cp Map: ON" if state["show_cp"] else "Cp Map: OFF")
        update()

    def on_toggle_charts(_event) -> None:
        state["show_charts"] = not state["show_charts"]
        btn_charts.label.set_text("Charts: ON" if state["show_charts"] else "Charts: OFF")
        sync_visibility()
        update()

    def on_save_json(_event) -> None:
        preset_path = Path(__file__).resolve().parent / "saved_design.json"
        save_design_json(design, preset_path)
        status_text.set_text(f"Saved preset to {preset_path}")
        fig.canvas.draw_idle()

    def on_load_json(_event) -> None:
        preset_path = Path(__file__).resolve().parent / "saved_design.json"
        if preset_path.is_file():
            loaded = load_design_json(preset_path)
            set_sliders_from_design(loaded)
            status_text.set_text(f"Loaded preset from {preset_path}")
        else:
            status_text.set_text(f"No saved preset found at {preset_path} — click 'Save JSON' first.")
        fig.canvas.draw_idle()

    def on_export(_event) -> None:
        if state["solver"] is not None:
            out_file = Path(f"{design.name.replace(' ', '_')}_cad.stl")
            n_tris = export_stl(state["solver"].meshes, out_file)
            status_text.set_text(f"Exported CAD mesh to {out_file.resolve()} ({n_tris:,} triangles)")
            fig.canvas.draw_idle()

    def on_reset(_event) -> None:
        set_sliders_from_design(base_design)
        s_alpha.set_val(4.0)
        s_mach.set_val(0.72)
        s_alt.set_val(10.0)
        s_elev.set_val(0.0)
        status_text.set_text("Design reset to default Falconet-X1.")

    btn_menu.on_clicked(on_menu)
    btn_tab_body.on_clicked(lambda _e: switch_tab("body"))
    btn_tab_wing.on_clicked(lambda _e: switch_tab("wing"))
    btn_tab_aero.on_clicked(lambda _e: switch_tab("aero"))
    btn_tab_mission.on_clicked(lambda _e: switch_tab("mission"))
    btn_tab_save.on_clicked(on_save_json)
    btn_tab_load.on_clicked(on_load_json)
    btn_tab_export.on_clicked(on_export)
    btn_tab_reset.on_clicked(on_reset)
    btn_trim.on_clicked(on_auto_trim)
    btn_flow.on_clicked(on_toggle_flow)
    btn_cp.on_clicked(on_toggle_cp)
    btn_charts.on_clicked(on_toggle_charts)

    for sl in (s_flen, s_fwid, s_fhei, s_fshape, s_fnose, s_fup, s_fhump, s_fwaist,
               s_span, s_chord, s_taper, s_sweep, s_dih, s_wx, s_alpha, s_mach, s_alt, s_elev):
        sl.on_changed(update)

    sync_visibility()
    update()
    plt.show()