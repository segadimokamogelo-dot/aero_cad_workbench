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
from geometry import AircraftDesign, default_business_jet, export_stl
from workbench_ui import launch_interactive_workbench, show_splash_screen


def run_batch(design: AircraftDesign, out_dir: Path, mach: float, altitude_m: float) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    solver = AeroSolver(design)

    stl_path = out_dir / f"{design.name.replace(' ', '_')}.stl"
    tri_count = export_stl(solver.meshes, stl_path)

    polar: List[AeroResult] = [solver.analyze(float(a), mach, altitude_m) for a in np.linspace(-4.0, 14.0, 19)]
    stab = solver.longitudinal_stability(mach, altitude_m)

    csv_path = out_dir / "aero_polar.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "alpha_deg", "mach", "altitude_m", "CL", "CD_total",
            "CD_induced", "CD_parasite", "CD_wave", "L_over_D",
            "CM_cg", "span_eff_e", "M_dd"
        ])
        for r in polar:
            writer.writerow([
                f"{r.alpha_deg:.2f}", f"{r.mach:.3f}", f"{r.altitude_m:.1f}",
                f"{r.cl:.5f}", f"{r.cd_total:.6f}", f"{r.cd_induced:.6f}",
                f"{r.cd_parasite:.6f}", f"{r.cd_wave:.6f}", f"{r.l_over_d:.3f}",
                f"{r.cm_cg:.5f}", f"{r.span_efficiency_e:.4f}", f"{r.drag_divergence_mach:.4f}",
            ])

    best_ld = max(polar, key=lambda x: x.l_over_d)
    summary = {
        "aircraft": design.name,
        "s_ref_m2": round(design.s_ref_m2, 3),
        "mac_m": round(design.mac_m, 3),
        "aspect_ratio": round(design.main_wing.aspect_ratio, 3),
        "total_wetted_area_m2": round(sum(m.wetted_area_m2 for m in solver.meshes), 2),
        "stl_triangles": tri_count,
        "flight_condition": {"mach": mach, "altitude_m": altitude_m},
        "best_ld_point": {
            "alpha_deg": round(best_ld.alpha_deg, 2),
            "cl": round(best_ld.cl, 4),
            "cd": round(best_ld.cd_total, 5),
            "l_over_d": round(best_ld.l_over_d, 2),
        },
        "parasite_drag_breakdown": {k: round(v, 6) for k, v in best_ld.component_cd0.items()},
        "stability": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in stab.items()},
    }
    (out_dir / "design_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=" * 74)
    print(f"AEROCAD WORKBENCH — BATCH REPORT: {design.name}")
    print("=" * 74)
    print(f"  S_ref = {design.s_ref_m2:.2f} m^2 | AR = {design.main_wing.aspect_ratio:.2f} | "
          f"MAC = {design.mac_m:.3f} m | Swet = {summary['total_wetted_area_m2']:.2f} m^2")
    print(f"  CAD Mesh Exported: {stl_path} ({tri_count:,} triangles)")
    print(f"  Condition: Mach {mach:.2f} @ {altitude_m:,.0f} m (Re_wing = {best_ld.reynolds_wing:.2e})")
    print(f"  Best L/D : {best_ld.l_over_d:.2f} @ alpha={best_ld.alpha_deg:.1f} deg "
          f"(CL={best_ld.cl:.3f}, CD={best_ld.cd_total:.5f}, e={best_ld.span_efficiency_e:.3f})")
    print(f"  Stability: CL_alpha={stab['cl_alpha_per_rad']:.2f}/rad | "
          f"Static Margin={stab['static_margin_mac']*100:.1f}% MAC | "
          f"X_np={stab['neutral_point_x_m']:.2f} m (CG={design.cg_x_m:.2f} m)")


def main() -> None:
    parser = argparse.ArgumentParser(description="AeroCAD Workbench — 3D Aircraft Design & VLM Solver")
    parser.add_argument("--batch", action="store_true", help="Run headless aerodynamic polar, stability & STL export")
    parser.add_argument("--out", type=str, default="aerocad_output", help="Output directory for --batch mode")
    parser.add_argument("--mach", type=float, default=0.72, help="Freestream Mach number for --batch mode")
    parser.add_argument("--alt", type=float, default=10000.0, help="Altitude in meters for --batch mode")
    parser.add_argument("--no-splash", action="store_true", help="Skip the startup logo splash screen")
    args = parser.parse_args()

    design = default_business_jet()
    if args.batch:
        run_batch(design, Path(args.out), mach=args.mach, altitude_m=args.alt)
    else:
        if not args.no_splash:
            show_splash_screen(duration_s=2.5)
        launch_interactive_workbench(design)


if __name__ == "__main__":
    main()