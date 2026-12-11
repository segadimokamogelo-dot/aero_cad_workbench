"""
Interactive 3D CAD, Airflow Streamlines, Cp Heatmap & Drag Polar Workbench UI.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from aero_solver import AeroSolver
from geometry import AircraftDesign, export_stl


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
    """Launch an interactive 3D aircraft CAD + Airflow + VLM aerodynamic dashboard."""
    from matplotlib import cm
    import matplotlib.pyplot as plt
    from matplotlib.widgets import Button, Slider
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    fig = plt.figure(figsize=(15.5, 9.2))
    fig.patch.set_facecolor("#0f172a")
    try:
        fig.canvas.manager.set_window_title(f"AeroCAD Workbench — {design.name}")
    except Exception:
        pass

    ax3d = fig.add_axes([0.02, 0.23, 0.55, 0.72], projection="3d")
    ax_cl = fig.add_axes([0.62, 0.72, 0.35, 0.22])
    ax_polar = fig.add_axes([0.62, 0.46, 0.35, 0.20])
    ax_cd = fig.add_axes([0.62, 0.22, 0.35, 0.18])

    slider_color = "#1e293b"
    ax_alpha = fig.add_axes([0.10, 0.15, 0.34, 0.023], facecolor=slider_color)
    ax_mach  = fig.add_axes([0.10, 0.11, 0.34, 0.023], facecolor=slider_color)
    ax_alt   = fig.add_axes([0.10, 0.07, 0.34, 0.023], facecolor=slider_color)
    ax_span  = fig.add_axes([0.58, 0.15, 0.34, 0.023], facecolor=slider_color)
    ax_sweep = fig.add_axes([0.58, 0.11, 0.34, 0.023], facecolor=slider_color)
    ax_taper = fig.add_axes([0.58, 0.07, 0.34, 0.023], facecolor=slider_color)

    ax_btn_flow = fig.add_axes([0.42, 0.015, 0.13, 0.038])
    ax_btn_cp   = fig.add_axes([0.57, 0.015, 0.13, 0.038])
    ax_btn_stl  = fig.add_axes([0.72, 0.015, 0.14, 0.038])

    s_alpha = Slider(ax_alpha, "AoA (deg)", -4.0, 14.0, valinit=4.0, valstep=0.5, color="#38bdf8")
    s_mach  = Slider(ax_mach,  "Mach",       0.20, 0.88, valinit=0.72, valstep=0.02, color="#38bdf8")
    s_alt   = Slider(ax_alt,   "Alt (km)",   0.0,  15.0, valinit=10.0, valstep=0.5, color="#38bdf8")
    s_span  = Slider(ax_span,  "Wing Span",  8.0,  22.0, valinit=design.main_wing.span_m, valstep=0.2, color="#34d399")
    s_sweep = Slider(ax_sweep, "Sweep (deg)", 0.0, 40.0, valinit=design.main_wing.sweep_qc_deg, valstep=1.0, color="#34d399")
    s_taper = Slider(ax_taper, "Taper",      0.20, 1.00, valinit=design.main_wing.taper_ratio, valstep=0.05, color="#34d399")

    btn_flow = Button(ax_btn_flow, "Airflow: ON", color="#0284c7", hovercolor="#0ea5e9")
    btn_cp   = Button(ax_btn_cp,   "Cp Map: ON",  color="#7c3aed", hovercolor="#8b5cf6")
    btn_stl  = Button(ax_btn_stl,  "Export STL CAD", color="#2563eb", hovercolor="#3b82f6")

    for sl in (s_alpha, s_mach, s_alt, s_span, s_sweep, s_taper):
        sl.label.set_color("#e2e8f0")
        sl.valtext.set_color("#e2e8f0")
    for b in (btn_flow, btn_cp, btn_stl):
        b.label.set_color("#ffffff")

    status_text = fig.text(0.02, 0.022, "", color="#cbd5e1", fontsize=9.0, family="monospace")
    state = {
        "geom_key": None,
        "polar_key": None,
        "solver": None,
        "polar_cd": None,
        "polar_cl": None,
        "show_flow": True,
        "show_cp": True,
    }

    def update(_val=None) -> None:
        geom_key = (round(s_span.val, 2), round(s_sweep.val, 2), round(s_taper.val, 3))
        if geom_key != state["geom_key"] or state["solver"] is None:
            design.main_wing.span_m = float(s_span.val)
            design.main_wing.sweep_qc_deg = float(s_sweep.val)
            design.main_wing.tip_chord_m = design.main_wing.root_chord_m * float(s_taper.val)
            state["solver"] = AeroSolver(design)
            state["geom_key"] = geom_key
            state["polar_key"] = None

        solver: AeroSolver = state["solver"]
        alpha, mach, alt_m = float(s_alpha.val), float(s_mach.val), float(s_alt.val) * 1000.0
        res = solver.analyze(alpha, mach, alt_m)
        stab = solver.longitudinal_stability(mach, alt_m)

        polar_key = (geom_key, round(mach, 2), round(alt_m, 0))
        if polar_key != state["polar_key"]:
            p_res = [solver.analyze(float(a), mach, alt_m) for a in np.linspace(-4.0, 14.0, 13)]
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
            paths = solver.compute_streamlines(alpha, mach, alt_m, n_lines=14, n_steps=34, step_len=0.40)
            for idx in range(paths.shape[0]):
                is_tip = idx in (0, paths.shape[0] - 1)
                ax3d.plot(
                    paths[idx, :, 0], paths[idx, :, 1], paths[idx, :, 2],
                    color="#fbbf24" if is_tip else "#22d3ee",
                    linewidth=1.5 if is_tip else 1.0,
                    alpha=0.90 if is_tip else 0.65,
                )

        half = max(design.fuselage.length_m, design.main_wing.span_m) * 0.55
        cx = 0.5 * design.fuselage.length_m
        ax3d.set_xlim(cx - half, cx + half)
        ax3d.set_ylim(-half, half)
        ax3d.set_zlim(-half * 0.6, half * 0.6)
        ax3d.set_title(
            f"{design.name}  |  CL={res.cl:.3f}   CD={res.cd_total:.5f}   L/D={res.l_over_d:.2f}   "
            f"SM={stab['static_margin_mac']*100:.1f}%",
            color="#f8fafc", fontsize=11, fontweight="bold",
        )
        ax3d.tick_params(colors="#94a3b8", labelsize=8)

        ax_cl.cla()
        ax_cl.set_facecolor("#1e293b")
        ax_cl.plot(res.spanwise_y, res.spanwise_cl, color="#38bdf8", lw=2.0, marker="o", ms=2.5)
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
        labels = list(res.component_cd0.keys()) + ["Induced", "Wave"]
        vals = [v * 1e4 for v in res.component_cd0.values()] + [res.cd_induced * 1e4, res.cd_wave * 1e4]
        ax_cd.barh(labels, vals, color=["#64748b"] * len(res.component_cd0) + ["#38bdf8", "#f43f5e"])
        ax_cd.set_title("Drag Breakdown [counts = CD x 10,000]", color="#f8fafc", fontsize=9.5)
        ax_cd.grid(True, axis="x", color="#334155", alpha=0.6)
        ax_cd.tick_params(colors="#cbd5e1", labelsize=7.5)

        status_text.set_text(
            f"S_ref={design.s_ref_m2:.2f} m2 | AR={design.main_wing.aspect_ratio:.2f} | "
            f"CM_cg={res.cm_cg:+.4f} | M_dd={res.drag_divergence_mach:.3f} | Re={res.reynolds_wing:.2e}"
        )
        fig.canvas.draw_idle()

    def on_toggle_flow(_event) -> None:
        state["show_flow"] = not state["show_flow"]
        btn_flow.label.set_text("Airflow: ON" if state["show_flow"] else "Airflow: OFF")
        update()

    def on_toggle_cp(_event) -> None:
        state["show_cp"] = not state["show_cp"]
        btn_cp.label.set_text("Cp Map: ON" if state["show_cp"] else "Cp Map: OFF")
        update()

    def on_export(_event) -> None:
        if state["solver"] is not None:
            out_file = Path(f"{design.name.replace(' ', '_')}_cad.stl")
            n_tris = export_stl(state["solver"].meshes, out_file)
            status_text.set_text(f"Exported CAD mesh to {out_file.resolve()} ({n_tris:,} triangles)")
            fig.canvas.draw_idle()

    for sl in (s_alpha, s_mach, s_alt, s_span, s_sweep, s_taper):
        sl.on_changed(update)
    btn_flow.on_clicked(on_toggle_flow)
    btn_cp.on_clicked(on_toggle_cp)
    btn_stl.on_clicked(on_export)
    update()
    plt.show()