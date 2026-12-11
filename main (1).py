"""
AeroCAD Workbench Entry Point & Headless Batch Runner.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List

import numpy as np

from aero_solver import AeroResult, AeroSolver
from geometry import (
    AircraftDesign,
    compute_fuselage_volume_m3,
    default_business_jet,
    export_stl,
    load_design_json,
)
from mission import evaluate_mission
from workbench_ui import launch_interactive_workbench, show_splash_screen


def run_batch(design: AircraftDesign, out_dir: Path, mach: float, altitude_m: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = AeroSolver(design)

    stl_path = out_dir / f"{design.name.replace(' ', '_')}.stl"
    tri_count = export_stl(solver.meshes, stl_path)
    fuse_vol = compute_fuselage_volume_m3(solver.meshes[0])
    swet_total = sum(m.wetted_area_m2 for m in solver.meshes)

    polar: List[AeroResult] = [solver.analyze(float(a), mach, altitude_m) for a in np.linspace(-4.0, 18.0, 23)]
    stab = solver.longitudinal_stability(mach, altitude_m)

    csv_path = out_dir / "aero_polar.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "alpha_deg", "mach", "altitude_m", "CL", "CD_total",
            "CD_induced", "CD_parasite", "CD_wave", "CD_sep",
            "L_over_D", "CM_cg", "span_eff_e", "stalled_pct", "M_dd"
        ])
        for r in polar:
            writer.writerow([
                f"{r.alpha_deg:.2f}", f"{r.mach:.3f}", f"{r.altitude_m:.1f}",
                f"{r.cl:.5f}", f"{r.cd_total:.6f}", f"{r.cd_induced:.6f}",
                f"{r.cd_parasite:.6f}", f"{r.cd_wave:.6f}", f"{r.cd_separation:.6f}",
                f"{r.l_over_d:.3f}", f"{r.cm_cg:.5f}", f"{r.span_efficiency_e:.4f}",
                f"{r.stalled_span_pct:.1f}", f"{r.drag_divergence_mach:.4f}",
            ])

    best_ld = max(polar, key=lambda x: x.l_over_d)
    trim_de = solver.find_trim_elevator(best_ld.alpha_deg, mach, altitude_m)
    mis = evaluate_mission(design, best_ld, fuse_vol, swet_total)

    summary = {
        "aircraft": design.name,
        "s_ref_m2": round(design.s_ref_m2, 3),
        "mac_m": round(design.mac_m, 3),
        "aspect_ratio": round(design.main_wing.aspect_ratio, 3),
        "fuselage_volume_m3": round(fuse_vol, 2),
        "total_wetted_area_m2": round(swet_total, 2),
        "stl_triangles": tri_count,
        "flight_condition": {"mach": mach, "altitude_m": altitude_m},
        "best_ld_point": {
            "alpha_deg": round(best_ld.alpha_deg, 2),
            "cl": round(best_ld.cl, 4),
            "cd": round(best_ld.cd_total, 5),
            "l_over_d": round(best_ld.l_over_d, 2),
            "trim_elevator_deg": round(trim_de, 2),
        },
        "mission": {
            "mtow_kg": round(mis.mtow_kg, 1),
            "fuel_mass_kg": round(mis.fuel_mass_kg, 1),
            "breguet_range_km": round(mis.breguet_range_km, 1),
            "breguet_endurance_hr": round(mis.breguet_endurance_hr, 2),
            "takeoff_dist_m": round(mis.takeoff_dist_m, 1),
        },
        "stability": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stab.items()},
    }
    (out_dir / "design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print(f"AEROCAD WORKBENCH — BATCH REPORT: {design.name}")
    print("=" * 74)
    print(f"  S_ref = {design.s_ref_m2:.2f} m^2 | AR = {design.main_wing.aspect_ratio:.2f} | "
          f"Vol = {fuse_vol:.1f} m^3 | Swet = {swet_total:.1f} m^2")
    print(f"  CAD Mesh Exported: {stl_path} ({tri_count:,} triangles)")
    print(f"  Best L/D : {best_ld.l_over_d:.2f} @ alpha={best_ld.alpha_deg:.1f} deg "
          f"(CL={best_ld.cl:.3f}, CD={best_ld.cd_total:.5f}, trim_de={trim_de:+.2f} deg)")
    print(f"  Mission  : MTOW={mis.mtow_kg:,.0f} kg | Fuel={mis.fuel_mass_kg:,.0f} kg | "
          f"Range={mis.breguet_range_km:,.0f} km | Takeoff={mis.takeoff_dist_m:,.0f} m")
    print(f"  Stability: CL_alpha={stab['cl_alpha_per_rad']:.2f}/rad | "
          f"Static Margin={stab['static_margin_mac']*100:.1f}% MAC | X_np={stab['neutral_point_x_m']:.2f} m")


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroCAD Workbench — 3D Aircraft Design & VLM Solver")
    parser.add_argument("--config", type=str, default="", help="Optional path to saved JSON design preset")
    parser.add_argument("--batch", action="store_true", help="Run headless aerodynamic polar, stability & STL export")
    parser.add_argument("--out", type=str, default="aerocad_output", help="Output directory for --batch mode")
    parser.add_argument("--mach", type=float, default=0.72, help="Freestream Mach number for --batch mode")
    parser.add_argument("--alt", type=float, default=10000.0, help="Altitude in meters for --batch mode")
    parser.add_argument("--no-splash", action="store_true", help="Skip the startup logo splash screen")
    args = parser.parse_args()

    design = load_design_json(Path(args.config)) if args.config else default_business_jet()
    if args.batch:
        run_batch(design, Path(args.out), mach=args.mach, altitude_m=args.alt)
    else:
        if not args.no_splash:
            show_splash_screen(duration_s=2.5)
        launch_interactive_workbench(design)


if __name__ == "__main__":
    main()