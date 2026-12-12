<p align="center">
  <img src="getzcotz-logo-animation.gif" alt="Getzcotz Logo" width="220" />
</p>

# AeroCAD Workbench

A modular Python 3D aircraft parametric CAD and aerodynamic analysis workbench, built with **Getzcotz**. Sculpt airframes in real time, visualize 3D airflow streamlines and wing pressure distributions, run Vortex Lattice Method (VLM) stability and drag analyses, and export watertight `.stl` CAD meshes.

## Features
- **Parametric 3D Aircraft CAD (`geometry.py`)**: Super-elliptical fuselage sculpting (length, width, height, cross-section shape, canopy hump, area-rule waisting), NACA 4-digit cambered wings/tails, engine nacelles, JSON preset save/load, and binary `.stl` export for SolidWorks/Blender/FreeCAD.
- **3D VLM & Drag Buildup (`aero_solver.py`)**: Vectorized Biot-Savart horseshoe vortex solver, Raymer component parasite drag buildup, Korn transonic wave drag, strip-wise $C_{l,\max}$ stall detection, elevator auto-trim, and RK2 3D airflow streamlines.
- **Mission & Weight Sizing (`mission.py`)**: Live MTOW, usable fuel volume, sea-level stall speed, takeoff ground roll, climb rate, and Breguet range/endurance estimates.
- **Interactive Workbench UI (`workbench_ui.py`)**: Uncluttered 3D CAD viewport with a collapsible **Main Menu** for Body & Shape, Wing & Tail, Flight & Trim, Mission Sizing, and Drag Polar / Spanwise Lift charts.
- **1976 U.S. Standard Atmosphere (`atmosphere.py`)**: Atmospheric properties from 0 to 86 km.

## Installation & Usage

```powershell
pip install numpy matplotlib
py main.py
```

### Headless Batch Mode (Polar CSV + Summary JSON + STL)
```powershell
py main.py --batch --mach 0.72 --alt 10000 --out aerocad_output
```

### Load a Saved Design Preset
```powershell
py main.py --config saved_design.json
```
```

### Load a Saved Design Preset
```powershell
py main.py --config saved_design.json
```
