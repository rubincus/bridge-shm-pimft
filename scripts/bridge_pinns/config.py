"""Configuration objects for the OpenSees/PINN bridge platform.

Units are kN, m, s. The vertical axis is global z.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Material:
    name: str
    E: float
    G: float
    density_weight: float
    alpha: float


@dataclass(frozen=True)
class FrameSection3D:
    name: str
    A: float
    Iy: float
    Iz: float
    J: float
    weight: float


@dataclass(frozen=True)
class CableSection3D:
    name: str
    A: float
    weight: float
    fpu: float


@dataclass(frozen=True)
class Vehicle:
    axle_loads: Tuple[float, ...]
    axle_spacings: Tuple[float, ...]


@dataclass(frozen=True)
class BridgeConfig3D:
    total_length: float
    main_span: float
    side_span: float
    deck_step: float
    deck_width: float
    cable_plane_y: float
    pylon_x: Tuple[float, float]
    pylon_base_z: float
    pylon_levels_z: Tuple[float, ...]
    deck_nonstructural_weight: float
    deck_material: Material
    pylon_material: Material
    cable_material: Material
    deck_section: FrameSection3D
    transverse_section: FrameSection3D
    pylon_lower_section: FrameSection3D
    pylon_upper_section: FrameSection3D
    cable_section: CableSection3D
    cable_anchor_x: Tuple[Tuple[float, ...], Tuple[float, ...]]
    cable_initial_stress_ratio: float
    vehicle: Vehicle
    transverse_reference_spacing: float = 10.0
    rayleigh_alpha_m: float = 0.0
    rayleigh_beta_k: float = 0.002
    fidelity_level: str = "MF"
    cable_tension_only: bool = False
    cable_sag_ernst: bool = False
    cable_prestress_mode: str = "equivalent_load"
    cable_initial_strain_overrides: Dict[str, float] = field(default_factory=dict)
    form_finding_tolerance: float = 0.05
    form_finding_iterations: int = 5
    construction_stages_enabled: bool = False
    foundation_flexible: bool = False
    foundation_translational_k: float = 5.0e8
    foundation_rotational_k: float = 5.0e10
    cable_discretization_segments: int = 1
    cable_catenary_sag_ratio: float = 0.0
    cable_catenary_targets: Tuple[str, ...] = ()


@dataclass(frozen=True)
class Damage:
    cable_area_loss: Dict[str, float] = field(default_factory=dict)
    cable_prestress_loss: Dict[str, float] = field(default_factory=dict)
    deck_stiffness_loss: Dict[str, float] = field(default_factory=dict)
    pylon_stiffness_loss: Dict[str, float] = field(default_factory=dict)
    bearing_stiffness_scale: float = 1.0


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    speed_mps: float = 18.0
    load_scale: float = 1.0
    lane: str = "center"
    temperature_uniform_c: float = 0.0
    deck_gradient_c: float = 0.0
    cable_temperature_c: float = 0.0
    damping_ratio: float = 0.01
    noise_snr_db: float = 40.0
    dropout_rate: float = 0.0
    damage: Damage = field(default_factory=Damage)
    seed: int = 0


@dataclass(frozen=True)
class Sensor:
    name: str
    kind: str
    target: str
    component: str


@dataclass(frozen=True)
class SensorLayout:
    sensors: Tuple[Sensor, ...]


def default_config() -> BridgeConfig3D:
    steel = Material("S355", E=210.0e6, G=80.769e6, density_weight=78.5, alpha=1.2e-5)
    concrete = Material("C45", E=36.0e6, G=15.0e6, density_weight=25.0, alpha=1.0e-5)
    cable = Material("Y1860", E=195.0e6, G=75.0e6, density_weight=78.5, alpha=1.2e-5)
    return BridgeConfig3D(
        total_length=400.0,
        main_span=200.0,
        side_span=100.0,
        deck_step=10.0,
        deck_width=16.0,
        cable_plane_y=7.0,
        pylon_x=(100.0, 300.0),
        pylon_base_z=-30.0,
        pylon_levels_z=(25.0, 55.0, 85.0),
        deck_nonstructural_weight=42.0,
        deck_material=steel,
        pylon_material=concrete,
        cable_material=cable,
        deck_section=FrameSection3D("deck_edge_box", A=0.95, Iy=10.0, Iz=22.0, J=7.5, weight=92.0),
        transverse_section=FrameSection3D("deck_transverse", A=0.45, Iy=1.2, Iz=2.8, J=0.8, weight=28.0),
        pylon_lower_section=FrameSection3D("pylon_lower", A=6.0, Iy=40.0, Iz=55.0, J=25.0, weight=150.0),
        pylon_upper_section=FrameSection3D("pylon_upper", A=4.5, Iy=22.0, Iz=30.0, J=14.0, weight=112.5),
        cable_section=CableSection3D("stay_group", A=0.0055, weight=78.5 * 0.0055, fpu=1860.0e3),
        cable_anchor_x=(
            (20.0, 40.0, 60.0, 80.0, 120.0, 140.0, 160.0, 180.0, 200.0),
            (200.0, 220.0, 240.0, 260.0, 280.0, 320.0, 340.0, 360.0, 380.0),
        ),
        cable_initial_stress_ratio=0.32,
        vehicle=Vehicle(
            axle_loads=(180.0, 180.0, 220.0, 220.0, 240.0, 240.0, 210.0, 210.0, 180.0),
            axle_spacings=(1.5, 1.5, 3.2, 1.5, 1.5, 3.8, 1.5, 1.5),
        ),
    )


def config_for_fidelity(level: str) -> BridgeConfig3D:
    """Return a reproducible LF/MF/HF model configuration.

    LF is intentionally coarse for screening, MF preserves the previously
    verified baseline, and HF activates the added physical ingredients used in
    Stage 5.
    """
    key = level.upper().strip()
    cfg = default_config()
    if key == "LF":
        return replace(
            cfg,
            deck_step=20.0,
            fidelity_level="LF",
            rayleigh_beta_k=0.0025,
        )
    if key == "MF":
        return replace(cfg, fidelity_level="MF")
    if key == "HF":
        return replace(
            cfg,
            deck_step=5.0,
            fidelity_level="HF",
            cable_tension_only=True,
            cable_sag_ernst=True,
            cable_prestress_mode="initial_strain",
            form_finding_iterations=15,
            construction_stages_enabled=True,
            foundation_flexible=True,
            rayleigh_beta_k=0.0015,
        )
    raise ValueError(f"Unknown fidelity level: {level}")


def deck_station_names(cfg: BridgeConfig3D) -> List[str]:
    n = int(round(cfg.total_length / cfg.deck_step))
    return [f"D{i:02d}" for i in range(n + 1)]


def default_sensor_layout() -> SensorLayout:
    sensors = [
        Sensor("uz_D10", "disp", "D10C", "uz"),
        Sensor("uz_D20", "disp", "D20C", "uz"),
        Sensor("uz_D30", "disp", "D30C", "uz"),
        Sensor("ax_D10", "accel", "D10C", "uz"),
        Sensor("ax_D20", "accel", "D20C", "uz"),
        Sensor("ax_D30", "accel", "D30C", "uz"),
        Sensor("drift_P1", "disp", "P1L_TOP", "ux"),
        Sensor("drift_P2", "disp", "P2R_TOP", "ux"),
        Sensor("stay_P1_020_L", "cable_force", "C_P1_L_020", "axial"),
        Sensor("stay_P1_160_R", "cable_force", "C_P1_R_160", "axial"),
        Sensor("stay_P2_240_L", "cable_force", "C_P2_L_240", "axial"),
        Sensor("stay_P2_380_R", "cable_force", "C_P2_R_380", "axial"),
    ]
    return SensorLayout(tuple(sensors))


def stay_force_dense_sensor_layout() -> SensorLayout:
    """Alternative B: denser paired stay-force instrumentation.

    Rationale: area loss and prestress loss first change axial-force
    redistribution in the stay system. Symmetric and near/far cable-force
    measurements should improve mechanism separation.
    """
    base = list(default_sensor_layout().sensors)
    extra = [
        Sensor("stay_P1_020_R", "cable_force", "C_P1_R_020", "axial"),
        Sensor("stay_P1_080_L", "cable_force", "C_P1_L_080", "axial"),
        Sensor("stay_P1_080_R", "cable_force", "C_P1_R_080", "axial"),
        Sensor("stay_P1_160_L", "cable_force", "C_P1_L_160", "axial"),
        Sensor("stay_P1_200_L", "cable_force", "C_P1_L_200", "axial"),
        Sensor("stay_P1_200_R", "cable_force", "C_P1_R_200", "axial"),
        Sensor("stay_P2_200_L", "cable_force", "C_P2_L_200", "axial"),
        Sensor("stay_P2_200_R", "cable_force", "C_P2_R_200", "axial"),
        Sensor("stay_P2_240_R", "cable_force", "C_P2_R_240", "axial"),
        Sensor("stay_P2_320_L", "cable_force", "C_P2_L_320", "axial"),
        Sensor("stay_P2_320_R", "cable_force", "C_P2_R_320", "axial"),
        Sensor("stay_P2_380_L", "cable_force", "C_P2_L_380", "axial"),
    ]
    names = {sensor.name for sensor in base}
    base.extend(sensor for sensor in extra if sensor.name not in names)
    return SensorLayout(tuple(base))


def hybrid_identifiability_sensor_layout() -> SensorLayout:
    """Alternative C: stay forces plus global deck/pylon observability.

    Rationale: cable-force sensors are locally strong, while vertical and
    lateral deck/pylon response captures global redistribution and torsion
    under eccentric moving loads.
    """
    base = list(stay_force_dense_sensor_layout().sensors)
    extra = [
        Sensor("uz_D05", "disp", "D05C", "uz"),
        Sensor("uz_D15", "disp", "D15C", "uz"),
        Sensor("uz_D25", "disp", "D25C", "uz"),
        Sensor("uz_D35", "disp", "D35C", "uz"),
        Sensor("uy_D10", "disp", "D10C", "uy"),
        Sensor("uy_D20", "disp", "D20C", "uy"),
        Sensor("uy_D30", "disp", "D30C", "uy"),
        Sensor("uz_D20L", "disp", "D20L", "uz"),
        Sensor("uz_D20R", "disp", "D20R", "uz"),
        Sensor("drift_P1_y", "disp", "P1R_TOP", "uy"),
        Sensor("drift_P2_y", "disp", "P2L_TOP", "uy"),
    ]
    names = {sensor.name for sensor in base}
    base.extend(sensor for sensor in extra if sensor.name not in names)
    return SensorLayout(tuple(base))


def bearing_support_sensor_layout() -> SensorLayout:
    """Alternative D: hybrid layout plus support-neighborhood observability.

    Rationale: bearing stiffness loss is expressed locally through support
    translations/rotations and near-support curvature before it becomes a
    clean cable-force signature.
    """
    base = list(hybrid_identifiability_sensor_layout().sensors)
    extra = [
        Sensor("sup_D00C_ux", "disp", "D00C", "ux"),
        Sensor("sup_D00C_uy", "disp", "D00C", "uy"),
        Sensor("sup_D00C_uz", "disp", "D00C", "uz"),
        Sensor("sup_D00L_uz", "disp", "D00L", "uz"),
        Sensor("sup_D00R_uz", "disp", "D00R", "uz"),
        Sensor("sup_D01C_uz", "disp", "D01C", "uz"),
        Sensor("sup_D02C_uz", "disp", "D02C", "uz"),
        Sensor("sup_D40C_ux", "disp", "D40C", "ux"),
        Sensor("sup_D40C_uy", "disp", "D40C", "uy"),
        Sensor("sup_D40C_uz", "disp", "D40C", "uz"),
        Sensor("sup_D40L_uz", "disp", "D40L", "uz"),
        Sensor("sup_D40R_uz", "disp", "D40R", "uz"),
        Sensor("sup_D39C_uz", "disp", "D39C", "uz"),
        Sensor("sup_D38C_uz", "disp", "D38C", "uz"),
        Sensor("sup_D00C_ry", "disp", "D00C", "ry"),
        Sensor("sup_D40C_ry", "disp", "D40C", "ry"),
    ]
    names = {sensor.name for sensor in base}
    base.extend(sensor for sensor in extra if sensor.name not in names)
    return SensorLayout(tuple(base))


def sensor_layout_by_name(name: str) -> SensorLayout:
    key = name.lower().strip()
    if key in {"base", "a", "actual"}:
        return default_sensor_layout()
    if key in {"stay_dense", "b", "cable_dense"}:
        return stay_force_dense_sensor_layout()
    if key in {"hybrid", "c"}:
        return hybrid_identifiability_sensor_layout()
    if key in {"bearing_support", "support", "d", "support_bearing"}:
        return bearing_support_sensor_layout()
    raise ValueError(f"Unknown sensor layout alternative: {name}")
