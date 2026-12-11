"""
Parametric 3D Aircraft Geometry Kernel, Multi-Station Sculpting, NACA Airfoils,
JSON Preset Save/Load & Binary STL CAD Export.
"""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Tuple

import numpy as np


# =============================================================================
# NACA 4-Digit Airfoil Geometry & Camber Slope
# =============================================================================
def parse_naca4(code: str) -> Tuple[float, float, float]:
    """Parse NACA 4-digit string (e.g. '2412') -> (m, p, t)."""
    clean = code.strip().upper().replace("NACA", "").strip()
    if len(clean) != 4 or not clean.isdigit():
        raise ValueError(f"Expected 4-digit NACA code, got '{code}'")
    return int(clean[0]) / 100.0, int(clean[1]) / 10.0, int(clean[2:]) / 100.0


def naca4_coordinates(
    code: str, n_points: int = 41
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate closed-TE NACA 4-digit airfoil upper and lower coordinates."""
    m, p, t = parse_naca4(code)
    beta = np.linspace(0.0, math.pi, n_points)
    x = 0.5 * (1.0 - np.cos(beta))

    yt = 5.0 * t * (
        0.2969 * np.sqrt(np.maximum(x, 0.0))
        - 0.1260 * x
        - 0.3516 * (x ** 2)
        + 0.2843 * (x ** 3)
        - 0.1036 * (x ** 4)
    )

    yc = np.zeros_like(x)
    dyc_dx = np.zeros_like(x)
    if m > 0.0 and p > 0.0:
        front = x < p
        back = ~front
        yc[front] = (m / (p ** 2)) * (2.0 * p * x[front] - x[front] ** 2)
        dyc_dx[front] = (2.0 * m / (p ** 2)) * (p - x[front])
        yc[back] = (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x[back] - x[back] ** 2)
        dyc_dx[back] = (2.0 * m / ((1.0 - p) ** 2)) * (p - x[back])

    theta = np.arctan(dyc_dx)
    return (
        x - yt * np.sin(theta),
        yc + yt * np.cos(theta),
        x + yt * np.sin(theta),
        yc - yt * np.cos(theta),
    )


def naca4_camber_slope(code: str, x_norm: np.ndarray) -> np.ndarray:
    """Exact camber-line slope dyc/dx at normalized chord locations x_norm."""
    m, p, _ = parse_naca4(code)
    slope = np.zeros_like(x_norm, dtype=float)
    if m <= 0.0 or p <= 0.0:
        return slope
    front = x_norm < p
    back = ~front
    slope[front] = (2.0 * m / (p ** 2)) * (p - x_norm[front])
    slope[back] = (2.0 * m / ((1.0 - p) ** 2)) * (p - x_norm[back])
    return slope


# =============================================================================
# Parametric Aircraft Specifications (incl. Multi-Station Fuselage Sculpting)
# =============================================================================
@dataclass
class FuselageSpec:
    length_m: float = 14.2
    max_width_m: float = 1.78
    max_height_m: float = 1.88
    nose_fraction: float = 0.25
    tail_fraction: float = 0.35
    nose_droop_m: float = 0.20
    tail_upsweep_m: float = 0.36
    superellipse_n: float = 2.2
    # Freeform multi-station sculpting modifiers
    cockpit_hump_m: float = 0.08     # Vertical canopy bulge around x/L = 0.22
    mid_waist_factor: float = 1.00   # Area-rule waisting (<1.0) or cargo bulge (>1.0) at x/L = 0.52
    n_stations: int = 36
    n_circumferential: int = 32

    @property
    def equivalent_diameter_m(self) -> float:
        return math.sqrt(self.max_width_m * self.max_height_m)

    @property
    def fineness_ratio(self) -> float:
        return self.length_m / max(self.equivalent_diameter_m, 1e-6)


@dataclass
class WingSpec:
    name: str
    span_m: float
    root_chord_m: float
    tip_chord_m: float
    sweep_qc_deg: float = 18.0
    dihedral_deg: float = 3.0
    root_incidence_deg: float = 2.0
    tip_twist_deg: float = -2.0
    airfoil: str = "2412"
    x_le_root_m: float = 4.8
    z_le_root_m: float = -0.35
    is_vertical: bool = False
    n_span_panels: int = 12
    n_chord_panels: int = 5
    interference_q: float = 1.02

    @property
    def taper_ratio(self) -> float:
        return self.tip_chord_m / max(self.root_chord_m, 1e-6)

    @property
    def area_m2(self) -> float:
        return 0.5 * (self.root_chord_m + self.tip_chord_m) * self.span_m

    @property
    def aspect_ratio(self) -> float:
        return (self.span_m ** 2) / max(self.area_m2, 1e-6)

    @property
    def mac_m(self) -> float:
        lam = self.taper_ratio
        return (2.0 / 3.0) * self.root_chord_m * ((1.0 + lam + lam ** 2) / (1.0 + lam))

    @property
    def thickness_to_chord(self) -> float:
        _, _, t = parse_naca4(self.airfoil)
        return t


@dataclass
class NacelleSpec:
    name: str = "EnginePod"
    length_m: float = 2.6
    max_radius_m: float = 0.42
    x_le_m: float = 5.4
    y_offset_m: float = 2.2
    z_offset_m: float = -0.65
    interference_q: float = 1.30


@dataclass
class AircraftDesign:
    name: str
    fuselage: FuselageSpec
    main_wing: WingSpec
    h_tail: WingSpec
    v_tail: WingSpec
    nacelles: List[NacelleSpec] = field(default_factory=list)
    cg_x_m: float = 7.20
    cg_z_m: float = 0.0
    airfoil_tech_factor: float = 0.90
    payload_mass_kg: float = 650.0
    max_thrust_sl_n: float = 28_000.0
    tsfc_kg_per_n_s: float = 1.85e-5

    @property
    def s_ref_m2(self) -> float:
        return self.main_wing.area_m2

    @property
    def mac_m(self) -> float:
        return self.main_wing.mac_m

    @property
    def span_m(self) -> float:
        return self.main_wing.span_m


def default_business_jet() -> AircraftDesign:
    """Reference light business jet / high-speed UAV configuration."""
    return AircraftDesign(
        name="AeroCAD Falconet-X1",
        fuselage=FuselageSpec(
            length_m=14.2,
            max_width_m=1.78,
            max_height_m=1.88,
            nose_fraction=0.25,
            tail_fraction=0.35,
            nose_droop_m=0.20,
            tail_upsweep_m=0.36,
            superellipse_n=2.2,
            cockpit_hump_m=0.08,
            mid_waist_factor=1.00,
        ),
        main_wing=WingSpec(
            name="MainWing",
            span_m=14.6,
            root_chord_m=2.55,
            tip_chord_m=1.05,
            sweep_qc_deg=22.0,
            dihedral_deg=3.5,
            root_incidence_deg=2.2,
            tip_twist_deg=-2.5,
            airfoil="2412",
            x_le_root_m=5.1,
            z_le_root_m=-0.45,
            n_span_panels=14,
            n_chord_panels=5,
            interference_q=1.02,
        ),
        h_tail=WingSpec(
            name="HorizontalTail",
            span_m=5.2,
            root_chord_m=1.35,
            tip_chord_m=0.68,
            sweep_qc_deg=26.0,
            dihedral_deg=0.0,
            root_incidence_deg=-1.2,
            tip_twist_deg=0.0,
            airfoil="0010",
            x_le_root_m=12.1,
            z_le_root_m=0.55,
            n_span_panels=8,
            n_chord_panels=4,
            interference_q=1.04,
        ),
        v_tail=WingSpec(
            name="VerticalTail",
            span_m=2.35,
            root_chord_m=1.85,
            tip_chord_m=0.85,
            sweep_qc_deg=32.0,
            dihedral_deg=0.0,
            root_incidence_deg=0.0,
            tip_twist_deg=0.0,
            airfoil="0010",
            x_le_root_m=11.6,
            z_le_root_m=0.45,
            is_vertical=True,
            n_span_panels=6,
            n_chord_panels=4,
            interference_q=1.05,
        ),
        nacelles=[
            NacelleSpec(
                name="TurbofanPod",
                length_m=2.5,
                max_radius_m=0.40,
                x_le_m=9.4,
                y_offset_m=1.22,
                z_offset_m=0.22,
                interference_q=1.30,
            )
        ],
        cg_x_m=7.20,
        cg_z_m=-0.10,
        airfoil_tech_factor=0.91,
        payload_mass_kg=650.0,
        max_thrust_sl_n=28_000.0,
        tsfc_kg_per_n_s=1.85e-5,
    )


def save_design_json(design: AircraftDesign, filepath: Path) -> None:
    """Save complete aircraft design to a portable JSON preset file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    filepath.write_text(json.dumps(asdict(design), indent=2), encoding="utf-8")


def load_design_json(filepath: Path) -> AircraftDesign:
    """Load an aircraft design from a JSON preset file."""
    raw = json.loads(filepath.read_text(encoding="utf-8"))
    return AircraftDesign(
        name=raw["name"],
        fuselage=FuselageSpec(**raw["fuselage"]),
        main_wing=WingSpec(**raw["main_wing"]),
        h_tail=WingSpec(**raw["h_tail"]),
        v_tail=WingSpec(**raw["v_tail"]),
        nacelles=[NacelleSpec(**n) for n in raw.get("nacelles", [])],
        cg_x_m=raw.get("cg_x_m", 7.20),
        cg_z_m=raw.get("cg_z_m", -0.10),
        airfoil_tech_factor=raw.get("airfoil_tech_factor", 0.90),
        payload_mass_kg=raw.get("payload_mass_kg", 650.0),
        max_thrust_sl_n=raw.get("max_thrust_sl_n", 28_000.0),
        tsfc_kg_per_n_s=raw.get("tsfc_kg_per_n_s", 1.85e-5),
    )


# =============================================================================
# 3D Surface Lofting & Binary STL Export
# =============================================================================
@dataclass
class SurfaceMesh:
    name: str
    X: np.ndarray
    Y: np.ndarray
    Z: np.ndarray
    wetted_area_m2: float


def compute_fuselage_volume_m3(mesh: SurfaceMesh) -> float:
    """Compute enclosed fuselage volume [m^3] by integrating station cross-section areas."""
    nu, _ = mesh.X.shape
    x_stations = mesh.X[:, 0]
    areas = np.zeros(nu)
    for i in range(nu):
        y = mesh.Y[i, :]
        z = mesh.Z[i, :]
        areas[i] = 0.5 * abs(float(np.dot(y, np.roll(z, -1)) - np.dot(z, np.roll(y, -1))))
    return float(np.trapezoid(areas, x_stations)) if hasattr(np, "trapezoid") else float(np.trapz(areas, x_stations))


def compute_structured_surface_area(X: np.ndarray, Y: np.ndarray, Z: np.ndarray) -> float:
    p00 = np.stack([X[:-1, :-1], Y[:-1, :-1], Z[:-1, :-1]], axis=-1)
    p10 = np.stack([X[1:, :-1],  Y[1:, :-1],  Z[1:, :-1]],  axis=-1)
    p01 = np.stack([X[:-1, 1:],  Y[:-1, 1:],  Z[:-1, 1:]],  axis=-1)
    p11 = np.stack([X[1:, 1:],   Y[1:, 1:],   Z[1:, 1:]],   axis=-1)
    tri1 = 0.5 * np.linalg.norm(np.cross(p10 - p00, p01 - p00), axis=-1)
    tri2 = 0.5 * np.linalg.norm(np.cross(p11 - p10, p01 - p10), axis=-1)
    return float(np.sum(tri1 + tri2))


def loft_fuselage(spec: FuselageSpec) -> SurfaceMesh:
    u = np.linspace(0.0, 1.0, spec.n_stations)
    theta = np.linspace(0.0, 2.0 * math.pi, spec.n_circumferential)
    rx = np.ones_like(u)
    rz = np.ones_like(u)
    z_center = np.zeros_like(u)
    nf, tf = max(spec.nose_fraction, 1e-4), max(spec.tail_fraction, 1e-4)

    for i, ui in enumerate(u):
        if ui < nf:
            s = ui / nf
            rx[i] = rz[i] = math.sin(0.5 * math.pi * s) ** 0.72
            z_center[i] = -spec.nose_droop_m * ((1.0 - s) ** 1.6)
        elif ui > 1.0 - tf:
            s = (1.0 - ui) / tf
            rx[i] = rz[i] = math.sin(0.5 * math.pi * s) ** 0.85
            z_center[i] = spec.tail_upsweep_m * ((1.0 - s) ** 1.5)

        # Freeform cockpit canopy hump (Gaussian centered at x/L = 0.22)
        hump = spec.cockpit_hump_m * math.exp(-((ui - 0.22) / 0.09) ** 2)
        rz[i] += hump / max(0.5 * spec.max_height_m, 0.2)
        z_center[i] += 0.35 * hump

        # Freeform mid-body area-rule waisting or cargo bulge (centered at x/L = 0.52)
        waist = 1.0 + (spec.mid_waist_factor - 1.0) * math.exp(-((ui - 0.52) / 0.16) ** 2)
        rx[i] *= max(waist, 0.35)
        rz[i] *= max(waist, 0.35)

    a = 0.5 * spec.max_width_m * rx[:, None]
    b = 0.5 * spec.max_height_m * rz[:, None]
    exp = 2.0 / max(spec.superellipse_n, 1.0)
    cos_t, sin_t = np.cos(theta)[None, :], np.sin(theta)[None, :]

    X = np.repeat((u * spec.length_m)[:, None], spec.n_circumferential, axis=1)
    Y = a * np.sign(cos_t) * (np.abs(cos_t) ** exp)
    Z = z_center[:, None] + b * np.sign(sin_t) * (np.abs(sin_t) ** exp)
    return SurfaceMesh("Fuselage", X, Y, Z, compute_structured_surface_area(X, Y, Z))


def loft_wing_half(spec: WingSpec, side: int = 1, n_airfoil_pts: int = 25) -> SurfaceMesh:
    xu, zu, xl, zl = naca4_coordinates(spec.airfoil, n_airfoil_pts)
    x_prof = np.concatenate([xu[::-1], xl[1:]])
    z_prof = np.concatenate([zu[::-1], zl[1:]])
    nv = len(x_prof)
    nu = max(spec.n_span_panels + 1, 6)
    eta = np.linspace(0.0, 1.0, nu)
    semi_span = spec.span_m if spec.is_vertical else 0.5 * spec.span_m

    X, Y, Z = np.zeros((nu, nv)), np.zeros((nu, nv)), np.zeros((nu, nv))
    tan_sweep = math.tan(math.radians(spec.sweep_qc_deg))
    tan_dih = math.tan(math.radians(spec.dihedral_deg))

    for i, e in enumerate(eta):
        chord = spec.root_chord_m + (spec.tip_chord_m - spec.root_chord_m) * e
        span_pos = e * semi_span
        x_qc = spec.x_le_root_m + 0.25 * spec.root_chord_m + span_pos * tan_sweep
        x_le = x_qc - 0.25 * chord
        twist_rad = math.radians(spec.root_incidence_deg + spec.tip_twist_deg * e)
        xc, zc = x_prof * chord, z_prof * chord
        xr = 0.25 * chord + (xc - 0.25 * chord) * math.cos(twist_rad) + zc * math.sin(twist_rad)
        zr = -(xc - 0.25 * chord) * math.sin(twist_rad) + zc * math.cos(twist_rad)

        if spec.is_vertical:
            X[i, :], Y[i, :], Z[i, :] = x_le + xr, zr, spec.z_le_root_m + span_pos
        else:
            X[i, :], Y[i, :], Z[i, :] = x_le + xr, side * span_pos, spec.z_le_root_m + span_pos * tan_dih + zr

    tag = spec.name if spec.is_vertical else f"{spec.name}_{'R' if side > 0 else 'L'}"
    return SurfaceMesh(tag, X, Y, Z, compute_structured_surface_area(X, Y, Z))


def loft_nacelle(spec: NacelleSpec, side: int = 1) -> SurfaceMesh:
    u = np.linspace(0.0, 1.0, 18)
    theta = np.linspace(0.0, 2.0 * math.pi, 24)
    r = spec.max_radius_m * (0.68 + 0.32 * np.sin(math.pi * u) ** 0.7)
    X = np.repeat((spec.x_le_m + u * spec.length_m)[:, None], len(theta), axis=1)
    Y = side * spec.y_offset_m + r[:, None] * np.cos(theta)[None, :]
    Z = spec.z_offset_m + r[:, None] * np.sin(theta)[None, :]
    return SurfaceMesh(f"{spec.name}_{'R' if side > 0 else 'L'}", X, Y, Z, compute_structured_surface_area(X, Y, Z))


def build_aircraft_meshes(design: AircraftDesign) -> List[SurfaceMesh]:
    meshes = [
        loft_fuselage(design.fuselage),
        loft_wing_half(design.main_wing, side=1),
        loft_wing_half(design.main_wing, side=-1),
        loft_wing_half(design.h_tail, side=1),
        loft_wing_half(design.h_tail, side=-1),
        loft_wing_half(design.v_tail, side=1),
    ]
    for nac in design.nacelles:
        if nac.y_offset_m > 1e-4:
            meshes.append(loft_nacelle(nac, side=1))
            meshes.append(loft_nacelle(nac, side=-1))
        else:
            meshes.append(loft_nacelle(nac, side=1))
    return meshes


def export_stl(meshes: List[SurfaceMesh], filepath: Path) -> int:
    """Export aircraft 3D surface meshes to a binary STL CAD file."""
    tris: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for m in meshes:
        nu, nv = m.X.shape
        for i in range(nu - 1):
            for j in range(nv - 1):
                p00 = np.array([m.X[i, j],     m.Y[i, j],     m.Z[i, j]])
                p10 = np.array([m.X[i + 1, j], m.Y[i + 1, j], m.Z[i + 1, j]])
                p01 = np.array([m.X[i, j + 1], m.Y[i, j + 1], m.Z[i, j + 1]])
                p11 = np.array([m.X[i + 1, j + 1], m.Y[i + 1, j + 1], m.Z[i + 1, j + 1]])
                tris.append((p00, p10, p01))
                tris.append((p10, p11, p01))

    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("wb") as f:
        header = f"AeroCAD Workbench Binary STL - {len(tris)} tris".encode("ascii")[:80].ljust(80, b" ")
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        for p1, p2, p3 in tris:
            n = np.cross(p2 - p1, p3 - p1)
            norm = float(np.linalg.norm(n))
            n = n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            f.write(struct.pack(
                "<12fH",
                float(n[0]), float(n[1]), float(n[2]),
                float(p1[0]), float(p1[1]), float(p1[2]),
                float(p2[0]), float(p2[1]), float(p2[2]),
                float(p3[0]), float(p3[1]), float(p3[2]),
                0,
            ))
    return len(tris)