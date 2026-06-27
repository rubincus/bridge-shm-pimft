"""OpenSeesPy implementation of the medium-fidelity 3D bridge model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
import openseespy.opensees as ops

from .config import BridgeConfig3D, FrameSection3D, Scenario, SensorLayout, default_config, default_sensor_layout


G_ACCEL = 9.81
COMPONENT_INDEX = {"ux": 1, "uy": 2, "uz": 3, "rx": 4, "ry": 5, "rz": 6}


@dataclass
class ScenarioResult:
    scenario_id: str
    time: np.ndarray
    vehicle_front_x: np.ndarray
    sensors: Dict[str, np.ndarray]
    deck_uz: np.ndarray
    cable_forces: Dict[str, np.ndarray]
    modal_frequencies_hz: np.ndarray
    metadata: Dict[str, float | str | int]


class OpenSeesBridge3D:
    def __init__(self, cfg: BridgeConfig3D | None = None, scenario: Scenario | None = None) -> None:
        self.cfg = cfg or default_config()
        self.scenario = scenario or Scenario("intact")
        self.node_tags: Dict[str, int] = {}
        self.element_tags: Dict[str, int] = {}
        self.cable_tags: Dict[str, int] = {}
        self.cable_segment_tags: Dict[str, List[int]] = {}
        self.cable_properties: Dict[str, Dict[str, float | str | bool]] = {}
        self.construction_stage_log: List[Dict[str, float | str | int]] = []
        self._next_node = 1
        self._next_element = 1
        self._next_material = 1
        self._next_pattern = 1

    def build(self) -> None:
        ops.wipe()
        ops.model("basic", "-ndm", 3, "-ndf", 6)
        self._define_transformations()
        self._create_deck_nodes()
        self._create_pylon_nodes()
        self._create_deck_elements()
        self._create_pylon_elements()
        self._create_cables()
        self._apply_supports()
        self._assign_masses()
        ops.rayleigh(
            self.cfg.rayleigh_alpha_m,
            0.0,
            0.0,
            max(self.cfg.rayleigh_beta_k, 2.0 * self.scenario.damping_ratio / (2.0 * np.pi * 1.2)),
        )

    def _define_transformations(self) -> None:
        ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)  # deck/transverse
        ops.geomTransf("PDelta", 2, 1.0, 0.0, 0.0)  # vertical pylons
        ops.geomTransf("Linear", 3, 0.0, 0.0, 1.0)

    def _add_node(self, name: str, x: float, y: float, z: float) -> int:
        if name in self.node_tags:
            return self.node_tags[name]
        tag = self._next_node
        self._next_node += 1
        self.node_tags[name] = tag
        ops.node(tag, float(x), float(y), float(z))
        return tag

    def _add_element_name(self, name: str) -> int:
        tag = self._next_element
        self._next_element += 1
        self.element_tags[name] = tag
        return tag

    def _create_deck_nodes(self) -> None:
        cfg = self.cfg
        n = int(round(cfg.total_length / cfg.deck_step))
        for i in range(n + 1):
            x = i * cfg.deck_step
            self._add_node(f"D{i:02d}L", x, -cfg.cable_plane_y, 0.0)
            self._add_node(f"D{i:02d}C", x, 0.0, 0.0)
            self._add_node(f"D{i:02d}R", x, cfg.cable_plane_y, 0.0)

    def _pylon_prefix(self, pylon_index: int) -> str:
        return f"P{pylon_index + 1}"

    def _create_pylon_nodes(self) -> None:
        cfg = self.cfg
        for p, x in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for side, y in (("L", -cfg.cable_plane_y), ("R", cfg.cable_plane_y)):
                self._add_node(f"{prefix}{side}_BASE", x, y, cfg.pylon_base_z)
                # deck-level node is the deck cable-plane node at the pylon station.
                deck_idx = int(round(x / cfg.deck_step))
                self.node_tags[f"{prefix}{side}_DECK"] = self.node_tags[f"D{deck_idx:02d}{side}"]
                for z in cfg.pylon_levels_z:
                    level_name = "TOP" if abs(z - max(cfg.pylon_levels_z)) < 1.0e-9 else f"Z{int(z):02d}"
                    self._add_node(f"{prefix}{side}_{level_name}", x, y, z)

    def _deck_stiffness_factor(self, x_mid: float) -> float:
        factor = 1.0
        for key, loss in self.scenario.damage.deck_stiffness_loss.items():
            try:
                x0, x1 = [float(v) for v in key.split("-")]
            except ValueError:
                continue
            if x0 <= x_mid <= x1:
                factor *= max(0.05, 1.0 - loss)
        return factor

    def _pylon_stiffness_factor(self, name: str) -> float:
        factor = 1.0
        for key, loss in self.scenario.damage.pylon_stiffness_loss.items():
            if key in name:
                factor *= max(0.05, 1.0 - loss)
        return factor

    def _elastic_beam(
        self,
        name: str,
        ni: str,
        nj: str,
        section_name: str,
        A: float,
        E: float,
        G: float,
        J: float,
        Iy: float,
        Iz: float,
        transf: int,
        stiffness_factor: float = 1.0,
    ) -> None:
        tag = self._add_element_name(name)
        ops.element(
            "elasticBeamColumn",
            tag,
            self.node_tags[ni],
            self.node_tags[nj],
            A,
            E * stiffness_factor,
            G * stiffness_factor,
            J * stiffness_factor,
            Iy * stiffness_factor,
            Iz * stiffness_factor,
            transf,
        )

    def _create_deck_elements(self) -> None:
        cfg = self.cfg
        sec = cfg.deck_section
        tsec = cfg.transverse_section
        n = int(round(cfg.total_length / cfg.deck_step))
        for i in range(n):
            x_mid = (i + 0.5) * cfg.deck_step
            factor = self._deck_stiffness_factor(x_mid)
            for side in ("L", "R"):
                self._elastic_beam(
                    f"E_D{i:02d}{side}",
                    f"D{i:02d}{side}",
                    f"D{i + 1:02d}{side}",
                    sec.name,
                    sec.A,
                    cfg.deck_material.E,
                    cfg.deck_material.G,
                    sec.J,
                    sec.Iy,
                    sec.Iz,
                    1,
                    factor,
                )
        for i in range(n + 1):
            t_factor = self._transverse_station_scale(i, n)
            for a, b, suffix in (("L", "C", "LC"), ("C", "R", "CR")):
                self._elastic_beam(
                    f"E_T{i:02d}{suffix}",
                    f"D{i:02d}{a}",
                    f"D{i:02d}{b}",
                    tsec.name,
                    tsec.A * t_factor,
                    cfg.deck_material.E,
                    cfg.deck_material.G,
                    tsec.J * t_factor,
                    tsec.Iy * t_factor,
                    tsec.Iz * t_factor,
                    1,
                    1.0,
                )

    def _create_pylon_elements(self) -> None:
        cfg = self.cfg
        for p, _ in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for side in ("L", "R"):
                chain = [f"{prefix}{side}_BASE", f"{prefix}{side}_DECK", f"{prefix}{side}_Z25", f"{prefix}{side}_Z55", f"{prefix}{side}_TOP"]
                for i in range(len(chain) - 1):
                    sec = cfg.pylon_lower_section if i < 2 else cfg.pylon_upper_section
                    name = f"E_{chain[i]}_{chain[i + 1]}"
                    self._elastic_beam(
                        name,
                        chain[i],
                        chain[i + 1],
                        sec.name,
                        sec.A,
                        cfg.pylon_material.E,
                        cfg.pylon_material.G,
                        sec.J,
                        sec.Iy,
                        sec.Iz,
                        2,
                        self._pylon_stiffness_factor(name),
                    )
            for level in ("Z25", "Z55", "TOP"):
                sec = cfg.pylon_upper_section
                self._elastic_beam(
                    f"E_{prefix}_X_{level}",
                    f"{prefix}L_{level}",
                    f"{prefix}R_{level}",
                    sec.name,
                    sec.A * 0.45,
                    cfg.pylon_material.E,
                    cfg.pylon_material.G,
                    sec.J * 0.25,
                    sec.Iy * 0.25,
                    sec.Iz * 0.25,
                    1,
                    1.0,
                )

    def _cable_factor(self, name: str, kind: str) -> float:
        data = self.scenario.damage.cable_area_loss if kind == "area" else self.scenario.damage.cable_prestress_loss
        return max(0.02, 1.0 - float(data.get(name, 0.0)))

    def _create_cables(self) -> None:
        cfg = self.cfg
        for p, x_values in enumerate(cfg.cable_anchor_x):
            prefix = self._pylon_prefix(p)
            for side in ("L", "R"):
                top = f"{prefix}{side}_TOP"
                for x in x_values:
                    station = int(round(x / cfg.deck_step))
                    deck = f"D{station:02d}{side}"
                    name = f"C_{prefix}_{side}_{int(x):03d}"
                    area = cfg.cable_section.A * self._cable_factor(name, "area")
                    length, horizontal_projection, vertical_projection = self._cable_chord_metrics(top, deck)
                    effective_E = self._cable_effective_modulus(name, length, horizontal_projection)
                    target_stress = self._cable_target_stress(name, effective_E)
                    initial_strain = self._cable_initial_strain_value(name, effective_E)
                    mat_tag = self._make_cable_material(name, effective_E, initial_strain)
                    path_nodes = self._cable_path_nodes(name, top, deck)
                    segment_tags = []
                    path_length = 0.0
                    for segment_index, (ni, nj) in enumerate(zip(path_nodes[:-1], path_nodes[1:]), start=1):
                        ele_name = name if len(path_nodes) == 2 else f"{name}_SEG{segment_index:02d}"
                        ele_tag = self._add_element_name(ele_name)
                        segment_tags.append(ele_tag)
                        ni_tag = self.node_tags[ni]
                        nj_tag = self.node_tags[nj]
                        xi = np.array(ops.nodeCoord(ni_tag), dtype=float)
                        xj = np.array(ops.nodeCoord(nj_tag), dtype=float)
                        path_length += float(np.linalg.norm(xj - xi))
                        try:
                            ops.element("corotTruss", ele_tag, ni_tag, nj_tag, area, mat_tag)
                        except Exception:
                            ops.element("Truss", ele_tag, ni_tag, nj_tag, area, mat_tag)
                    self.cable_tags[name] = segment_tags[0]
                    self.cable_segment_tags[name] = segment_tags
                    self.cable_properties[name] = {
                        "area_m2": area,
                        "length_m": path_length,
                        "chord_length_m": length,
                        "horizontal_projection_m": horizontal_projection,
                        "vertical_projection_m": vertical_projection,
                        "cable_segments": len(segment_tags),
                        "catenary_sag_m": self._cable_sag(name, horizontal_projection),
                        "effective_E_kN_m2": effective_E,
                        "target_stress_kN_m2": target_stress,
                        "target_force_kN": target_stress * area,
                        "initial_strain": initial_strain,
                        "tension_only": bool(cfg.cable_tension_only),
                        "sag_ernst": bool(cfg.cable_sag_ernst),
                        "prestress_mode": cfg.cable_prestress_mode,
                    }

    def _cable_segment_count(self, name: str) -> int:
        cfg = self.cfg
        if cfg.cable_catenary_targets and name not in cfg.cable_catenary_targets:
            return 1
        return max(1, int(cfg.cable_discretization_segments))

    def _cable_sag(self, name: str, horizontal_projection: float) -> float:
        if self._cable_segment_count(name) <= 1:
            return 0.0
        return max(0.0, self.cfg.cable_catenary_sag_ratio * horizontal_projection)

    def _cable_path_nodes(self, name: str, top: str, deck: str) -> List[str]:
        segments = self._cable_segment_count(name)
        if segments <= 1:
            return [top, deck]
        top_tag = self.node_tags[top]
        deck_tag = self.node_tags[deck]
        xi = np.array(ops.nodeCoord(top_tag), dtype=float)
        xj = np.array(ops.nodeCoord(deck_tag), dtype=float)
        horizontal = float(np.linalg.norm((xj - xi)[:2]))
        sag = self._cable_sag(name, horizontal)
        nodes = [top]
        for i in range(1, segments):
            t = i / segments
            coord = (1.0 - t) * xi + t * xj
            coord[2] -= 4.0 * sag * t * (1.0 - t)
            node_name = f"{name}_S{i:02d}"
            self._add_node(node_name, coord[0], coord[1], coord[2])
            ops.fix(self.node_tags[node_name], 0, 0, 0, 1, 1, 1)
            nodes.append(node_name)
        nodes.append(deck)
        return nodes

    def _cable_chord_metrics(self, top: str, deck: str) -> Tuple[float, float, float]:
        xi = np.array(ops.nodeCoord(self.node_tags[top]), dtype=float)
        xj = np.array(ops.nodeCoord(self.node_tags[deck]), dtype=float)
        delta = xj - xi
        length = float(np.linalg.norm(delta))
        horizontal = float(np.linalg.norm(delta[:2]))
        vertical = float(abs(delta[2]))
        return length, horizontal, vertical

    def _cable_effective_modulus(self, name: str, length: float, horizontal_projection: float) -> float:
        del length
        cfg = self.cfg
        E = cfg.cable_material.E
        if not cfg.cable_sag_ernst:
            return E
        stress = max(0.05 * cfg.cable_section.fpu, cfg.cable_initial_stress_ratio * cfg.cable_section.fpu * self._cable_factor(name, "prestress"))
        gamma = cfg.cable_section.weight / max(cfg.cable_section.A, 1.0e-12)
        sag_term = (gamma * gamma * horizontal_projection * horizontal_projection * E) / (12.0 * stress**3)
        effective = E / (1.0 + max(0.0, sag_term))
        return float(np.clip(effective, 0.35 * E, E))

    def _cable_target_stress(self, name: str, effective_E: float) -> float:
        cfg = self.cfg
        prestress_factor = self._cable_factor(name, "prestress")
        target = cfg.cable_initial_stress_ratio * cfg.cable_section.fpu * prestress_factor
        thermal = effective_E * cfg.cable_material.alpha * self.scenario.cable_temperature_c
        return max(0.02 * cfg.cable_section.fpu, target - thermal)

    def _cable_initial_strain_value(self, name: str, effective_E: float) -> float:
        cfg = self.cfg
        if cfg.cable_prestress_mode.lower() not in {"initial_strain", "undeformed_length"}:
            return 0.0
        if name in cfg.cable_initial_strain_overrides:
            raw = cfg.cable_initial_strain_overrides[name] * self._cable_factor(name, "prestress")
            raw -= cfg.cable_material.alpha * self.scenario.cable_temperature_c
            return max(0.0, float(raw))
        return self._cable_target_stress(name, effective_E) / max(effective_E, 1.0e-12)

    def _make_cable_material(self, name: str, effective_E: float, initial_strain: float) -> int:
        cfg = self.cfg
        base_tag = self._next_material
        self._next_material += 1
        if cfg.cable_tension_only:
            yield_stress = 0.95 * cfg.cable_section.fpu
            ops.uniaxialMaterial("ElasticPPGap", base_tag, effective_E, yield_stress, 0.0, 0.0)
        else:
            ops.uniaxialMaterial("Elastic", base_tag, effective_E)
        if cfg.cable_prestress_mode.lower() in {"initial_strain", "undeformed_length"}:
            mat_tag = self._next_material
            self._next_material += 1
            ops.uniaxialMaterial("InitStrainMaterial", mat_tag, base_tag, initial_strain)
            return mat_tag
        return base_tag

    def _apply_supports(self) -> None:
        cfg = self.cfg
        for p, _ in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for side in ("L", "R"):
                base = f"{prefix}{side}_BASE"
                if cfg.foundation_flexible:
                    self._foundation_spring(f"F_{base}", base)
                else:
                    ops.fix(self.node_tags[base], 1, 1, 1, 1, 1, 1)
        scale = max(0.05, self.scenario.damage.bearing_stiffness_scale)
        k_vert = 2.0e8 * scale
        k_trans = 8.0e7 * scale
        k_long_fixed = 1.0e8 * scale
        k_long_free = 2.0e5 * scale
        last_station = int(round(self.cfg.total_length / self.cfg.deck_step))
        for side in ("L", "R", "C"):
            self._bearing_spring(f"B00{side}", f"D00{side}", k_long_fixed, k_trans, k_vert)
            self._bearing_spring(f"B{last_station:02d}{side}", f"D{last_station:02d}{side}", k_long_free, k_trans, k_vert)

    def _foundation_spring(self, name: str, base_node: str) -> None:
        cfg = self.cfg
        coord = ops.nodeCoord(self.node_tags[base_node])
        ground = self._add_node(f"{name}_GROUND", coord[0], coord[1], coord[2])
        ops.fix(ground, 1, 1, 1, 1, 1, 1)
        stiffnesses = (
            cfg.foundation_translational_k,
            cfg.foundation_translational_k,
            cfg.foundation_translational_k,
            cfg.foundation_rotational_k,
            cfg.foundation_rotational_k,
            cfg.foundation_rotational_k,
        )
        mats = []
        for k in stiffnesses:
            mat = self._next_material
            self._next_material += 1
            ops.uniaxialMaterial("Elastic", mat, k)
            mats.append(mat)
        tag = self._add_element_name(name)
        ops.element("zeroLength", tag, ground, self.node_tags[base_node], "-mat", *mats, "-dir", 1, 2, 3, 4, 5, 6)

    def _bearing_spring(self, name: str, deck_node: str, kx: float, ky: float, kz: float) -> None:
        coord = ops.nodeCoord(self.node_tags[deck_node])
        ground = self._add_node(f"{name}_GROUND", coord[0], coord[1], coord[2])
        ops.fix(ground, 1, 1, 1, 1, 1, 1)
        mats = []
        for k in (kx, ky, kz):
            mat = self._next_material
            self._next_material += 1
            ops.uniaxialMaterial("Elastic", mat, k)
            mats.append(mat)
        tag = self._add_element_name(name)
        ops.element("zeroLength", tag, ground, self.node_tags[deck_node], "-mat", *mats, "-dir", 1, 2, 3)

    def _assign_masses(self) -> None:
        cfg = self.cfg
        masses: Dict[int, np.ndarray] = {}

        def add_mass(node_name: str, translational_mass: float, rotational_mass: float = 0.0) -> None:
            tag = self.node_tags[node_name]
            if tag not in masses:
                masses[tag] = np.zeros(6, dtype=float)
            masses[tag][:3] += translational_mass
            masses[tag][3:] += rotational_mass

        def add_mass_to_tag(tag: int, translational_mass: float, rotational_mass: float = 0.0) -> None:
            if tag not in masses:
                masses[tag] = np.zeros(6, dtype=float)
            masses[tag][:3] += translational_mass
            masses[tag][3:] += rotational_mass

        n = int(round(cfg.total_length / cfg.deck_step))
        total_deck_weight = 2.0 * cfg.deck_section.weight + cfg.deck_nonstructural_weight
        for i in range(n + 1):
            tributary = cfg.deck_step
            if i in (0, n):
                tributary *= 0.5
            m_total = total_deck_weight * tributary / G_ACCEL
            for side, factor in (("L", 0.28), ("C", 0.44), ("R", 0.28)):
                mass = m_total * factor
                add_mass(f"D{i:02d}{side}", mass, mass * 0.5)

            half_transverse_mass = (
                cfg.transverse_section.weight * cfg.cable_plane_y * self._transverse_station_scale(i, n) / G_ACCEL
            )
            add_mass(f"D{i:02d}L", 0.5 * half_transverse_mass, 0.05 * half_transverse_mass)
            add_mass(f"D{i:02d}C", 1.0 * half_transverse_mass, 0.10 * half_transverse_mass)
            add_mass(f"D{i:02d}R", 0.5 * half_transverse_mass, 0.05 * half_transverse_mass)

        for ni, nj, sec, length in self._pylon_vertical_segments():
            mass = sec.weight * length / G_ACCEL
            add_mass(ni, 0.5 * mass, 0.20 * mass)
            add_mass(nj, 0.5 * mass, 0.20 * mass)

        for p, _ in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for level in ("Z25", "Z55", "TOP"):
                mass = cfg.pylon_upper_section.weight * 0.45 * (2.0 * cfg.cable_plane_y) / G_ACCEL
                add_mass(f"{prefix}L_{level}", 0.5 * mass, 0.10 * mass)
                add_mass(f"{prefix}R_{level}", 0.5 * mass, 0.10 * mass)

        for name, tags in self.cable_segment_tags.items():
            for tag in tags:
                ni, nj = self._element_nodes(tag)
                xi = np.array(ops.nodeCoord(ni), dtype=float)
                xj = np.array(ops.nodeCoord(nj), dtype=float)
                mass = self._cable_weight_per_m(name) * float(np.linalg.norm(xj - xi)) / G_ACCEL
                add_mass_to_tag(ni, 0.5 * mass, 0.0)
                add_mass_to_tag(nj, 0.5 * mass, 0.0)

        for tag in sorted(masses):
            m = masses[tag]
            ops.mass(tag, *m)

    def _new_pattern(self) -> int:
        tag = self._next_pattern
        self._next_pattern += 1
        ops.timeSeries("Linear", tag)
        ops.pattern("Plain", tag, tag)
        return tag

    @staticmethod
    def _add_load_to_tag(loads: Dict[int, np.ndarray], tag: int, values: Iterable[float]) -> None:
        if tag not in loads:
            loads[tag] = np.zeros(6, dtype=float)
        loads[tag] += np.array(tuple(values), dtype=float)

    def _add_vertical_load(self, loads: Dict[int, np.ndarray], node_name: str, pz: float) -> None:
        self._add_load_to_tag(loads, self.node_tags[node_name], (0.0, 0.0, pz, 0.0, 0.0, 0.0))

    @staticmethod
    def _commit_loads(loads: Dict[int, np.ndarray]) -> None:
        for tag in sorted(loads):
            ops.load(tag, *loads[tag])

    def _cable_weight_per_m(self, name: str) -> float:
        return self.cfg.cable_section.weight * self._cable_factor(name, "area")

    def _station_tributary(self, station: int, n: int) -> float:
        tributary = self.cfg.deck_step
        if station in (0, n):
            tributary *= 0.5
        return tributary

    def _transverse_station_scale(self, station: int, n: int) -> float:
        return self._station_tributary(station, n) / self.cfg.transverse_reference_spacing

    def _pylon_vertical_segments(self) -> Iterable[Tuple[str, str, FrameSection3D, float]]:
        cfg = self.cfg
        for p, _ in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for side in ("L", "R"):
                chain = [
                    f"{prefix}{side}_BASE",
                    f"{prefix}{side}_DECK",
                    f"{prefix}{side}_Z25",
                    f"{prefix}{side}_Z55",
                    f"{prefix}{side}_TOP",
                ]
                for i in range(len(chain) - 1):
                    sec = cfg.pylon_lower_section if i < 2 else cfg.pylon_upper_section
                    ni, nj = chain[i], chain[i + 1]
                    xi = np.array(ops.nodeCoord(self.node_tags[ni]), dtype=float)
                    xj = np.array(ops.nodeCoord(self.node_tags[nj]), dtype=float)
                    yield ni, nj, sec, float(np.linalg.norm(xj - xi))

    def dead_load_ledger(self) -> Dict[str, float]:
        """Return an auditable self-weight ledger in kN for the built model."""
        cfg = self.cfg
        n = int(round(cfg.total_length / cfg.deck_step))
        cable_weight = 0.0
        for name, tags in self.cable_segment_tags.items():
            for tag in tags:
                ni, nj = self._element_nodes(tag)
                xi = np.array(ops.nodeCoord(ni), dtype=float)
                xj = np.array(ops.nodeCoord(nj), dtype=float)
                cable_weight += self._cable_weight_per_m(name) * float(np.linalg.norm(xj - xi))

        pylon_vertical = sum(sec.weight * length for _, _, sec, length in self._pylon_vertical_segments())
        pylon_crossbeams = len(cfg.pylon_x) * len(cfg.pylon_levels_z) * cfg.pylon_upper_section.weight * 0.45 * (
            2.0 * cfg.cable_plane_y
        )
        transverse = sum(
            2.0 * cfg.transverse_section.weight * cfg.cable_plane_y * self._transverse_station_scale(i, n)
            for i in range(n + 1)
        )
        ledger = {
            "deck_longitudinal_kN": 2.0 * cfg.deck_section.weight * cfg.total_length,
            "deck_nonstructural_kN": cfg.deck_nonstructural_weight * cfg.total_length,
            "deck_transverse_kN": transverse,
            "pylon_vertical_kN": pylon_vertical,
            "pylon_crossbeams_kN": pylon_crossbeams,
            "cables_kN": cable_weight,
        }
        ledger["total_kN"] = float(sum(ledger.values()))
        return ledger

    def apply_dead_loads(self, scale: float = 1.0) -> None:
        cfg = self.cfg
        self._new_pattern()
        loads: Dict[int, np.ndarray] = {}
        n = int(round(cfg.total_length / cfg.deck_step))
        total_deck_weight = 2.0 * cfg.deck_section.weight + cfg.deck_nonstructural_weight
        for i in range(n + 1):
            tributary = cfg.deck_step
            if i in (0, n):
                tributary *= 0.5
            load_total = total_deck_weight * tributary
            for side, factor in (("L", 0.28), ("C", 0.44), ("R", 0.28)):
                self._add_vertical_load(loads, f"D{i:02d}{side}", -load_total * factor)

            half_transverse = cfg.transverse_section.weight * cfg.cable_plane_y * self._transverse_station_scale(i, n)
            self._add_vertical_load(loads, f"D{i:02d}L", -0.5 * half_transverse)
            self._add_vertical_load(loads, f"D{i:02d}C", -1.0 * half_transverse)
            self._add_vertical_load(loads, f"D{i:02d}R", -0.5 * half_transverse)

        for ni, nj, sec, length in self._pylon_vertical_segments():
            segment_weight = sec.weight * length
            self._add_vertical_load(loads, ni, -0.5 * segment_weight)
            self._add_vertical_load(loads, nj, -0.5 * segment_weight)

        for p, _ in enumerate(cfg.pylon_x):
            prefix = self._pylon_prefix(p)
            for level in ("Z25", "Z55", "TOP"):
                weight = cfg.pylon_upper_section.weight * 0.45 * (2.0 * cfg.cable_plane_y)
                self._add_vertical_load(loads, f"{prefix}L_{level}", -0.5 * weight)
                self._add_vertical_load(loads, f"{prefix}R_{level}", -0.5 * weight)

        for name, tags in self.cable_segment_tags.items():
            for tag in tags:
                ni, nj = self._element_nodes(tag)
                xi = np.array(ops.nodeCoord(ni), dtype=float)
                xj = np.array(ops.nodeCoord(nj), dtype=float)
                length = float(np.linalg.norm(xj - xi))
                cable_load = self._cable_weight_per_m(name) * length
                self._add_load_to_tag(loads, ni, (0.0, 0.0, -0.5 * cable_load, 0.0, 0.0, 0.0))
                self._add_load_to_tag(loads, nj, (0.0, 0.0, -0.5 * cable_load, 0.0, 0.0, 0.0))
        if scale != 1.0:
            for tag in loads:
                loads[tag] *= scale
        self._commit_loads(loads)

    def apply_prestress_loads(self, scale: float = 1.0) -> None:
        cfg = self.cfg
        if cfg.cable_prestress_mode.lower() in {"initial_strain", "undeformed_length"}:
            return
        self._new_pattern()
        loads: Dict[int, np.ndarray] = {}
        for name, tags in self.cable_segment_tags.items():
            for tag in tags:
                ni, nj = self._element_nodes(tag)
                xi = np.array(ops.nodeCoord(ni), dtype=float)
                xj = np.array(ops.nodeCoord(nj), dtype=float)
                direction = xj - xi
                length = float(np.linalg.norm(direction))
                unit = direction / length
                area = self._cable_area_from_name(name)
                prestress_factor = self._cable_factor(name, "prestress")
                target = cfg.cable_initial_stress_ratio * cfg.cable_section.fpu * area * prestress_factor
                thermal = cfg.cable_material.E * area * cfg.cable_material.alpha * self.scenario.cable_temperature_c
                force = max(0.02 * cfg.cable_section.fpu * area, target - thermal) * scale
                self._add_load_to_tag(loads, ni, (*tuple(force * unit), 0.0, 0.0, 0.0))
                self._add_load_to_tag(loads, nj, (*tuple(-force * unit), 0.0, 0.0, 0.0))
        self._commit_loads(loads)

    def _cable_area_from_name(self, name: str) -> float:
        return self.cfg.cable_section.A * self._cable_factor(name, "area")

    def _element_nodes(self, element_tag: int) -> Tuple[int, int]:
        nodes = ops.eleNodes(element_tag)
        return int(nodes[0]), int(nodes[1])

    def apply_vehicle_loads(self, front_x: float) -> None:
        cfg = self.cfg
        self._new_pattern()
        loads: Dict[int, np.ndarray] = {}
        offsets = [0.0]
        for spacing in cfg.vehicle.axle_spacings:
            offsets.append(offsets[-1] + spacing)
        lane_y = {"left": -0.5 * cfg.cable_plane_y, "center": 0.0, "right": 0.5 * cfg.cable_plane_y}.get(
            self.scenario.lane, 0.0
        )
        for load, offset in zip(cfg.vehicle.axle_loads, offsets):
            x = front_x - offset
            if 0.0 <= x <= cfg.total_length:
                self._apply_vertical_deck_point_load(loads, x, lane_y, -load * self.scenario.load_scale)
        self._commit_loads(loads)

    def _apply_vertical_deck_point_load(self, loads: Dict[int, np.ndarray], x: float, y: float, pz: float) -> None:
        cfg = self.cfg
        i0 = int(np.floor(x / cfg.deck_step))
        i1 = min(i0 + 1, int(round(cfg.total_length / cfg.deck_step)))
        xi = i0 * cfg.deck_step
        wx1 = 0.0 if i0 == i1 else (x - xi) / cfg.deck_step
        wx0 = 1.0 - wx1
        y_points = np.array([-cfg.cable_plane_y, 0.0, cfg.cable_plane_y])
        names = ("L", "C", "R")
        y_weights = np.maximum(0.0, 1.0 - np.abs(y_points - y) / cfg.cable_plane_y)
        y_weights = y_weights / y_weights.sum()
        for idx, wx in ((i0, wx0), (i1, wx1)):
            for suffix, wy in zip(names, y_weights):
                self._add_vertical_load(loads, f"D{idx:02d}{suffix}", pz * wx * float(wy))

    def analyze_static(self, steps: int = 1) -> int:
        ops.wipeAnalysis()
        ops.system("BandGeneral")
        ops.numberer("RCM")
        ops.constraints("Transformation")
        ops.test("NormDispIncr", 1.0e-8, 50)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0 / steps)
        ops.analysis("Static")
        return int(ops.analyze(steps))

    def initialize_service_state(self) -> int:
        if self.cfg.construction_stages_enabled:
            return self.initialize_service_state_staged()
        self.apply_dead_loads()
        self.apply_prestress_loads()
        ok = self.analyze_static(steps=4)
        ops.loadConst("-time", 0.0)
        return ok

    def initialize_service_state_staged(self) -> int:
        """Apply service loads through auditable construction-like increments."""
        self.construction_stage_log = []
        stages = [
            ("dead_load_40pct", lambda: self.apply_dead_loads(scale=0.40), 3),
            ("dead_load_60pct", lambda: self.apply_dead_loads(scale=0.60), 4),
        ]
        if self.cfg.cable_prestress_mode.lower() not in {"initial_strain", "undeformed_length"}:
            stages.append(("stay_prestress_equivalent_load", lambda: self.apply_prestress_loads(scale=1.0), 3))

        for stage_name, apply_load, steps in stages:
            apply_load()
            ok = self.analyze_static(steps=steps)
            self.construction_stage_log.append(self._stage_snapshot(stage_name, ok, steps))
            if ok != 0:
                return ok
            ops.loadConst("-time", 0.0)

        if self.cfg.cable_prestress_mode.lower() in {"initial_strain", "undeformed_length"}:
            self.construction_stage_log.append(self._stage_snapshot("stay_prestress_initial_strain_active", 0, 0))
        ops.loadConst("-time", 0.0)
        return 0

    def _stage_snapshot(self, stage_name: str, ok: int, steps: int) -> Dict[str, float | str | int]:
        try:
            deck_uz = self.deck_vertical_displacements()
            min_uz = float(np.nanmin(deck_uz))
            max_abs_uz = float(np.nanmax(np.abs(deck_uz)))
        except Exception:
            min_uz = float("nan")
            max_abs_uz = float("nan")
        forces = self.cable_forces() if self.cable_tags else {}
        force_values = np.array(list(forces.values()), dtype=float) if forces else np.array([], dtype=float)
        return {
            "stage": stage_name,
            "analysis_ok": int(ok),
            "steps": int(steps),
            "min_deck_uz_m": min_uz,
            "max_abs_deck_uz_m": max_abs_uz,
            "min_cable_force_kN": float(np.nanmin(force_values)) if len(force_values) else float("nan"),
            "max_cable_force_kN": float(np.nanmax(force_values)) if len(force_values) else float("nan"),
        }

    def modal_frequencies(self, modes: int = 8) -> np.ndarray:
        try:
            lambdas = np.array(ops.eigen(modes), dtype=float)
            lambdas = lambdas[lambdas > 1.0e-9]
            return np.sqrt(lambdas) / (2.0 * np.pi)
        except Exception:
            return np.array([], dtype=float)

    def deck_vertical_displacements(self) -> np.ndarray:
        values = []
        n = int(round(self.cfg.total_length / self.cfg.deck_step))
        for i in range(n + 1):
            values.append(ops.nodeDisp(self.node_tags[f"D{i:02d}C"], 3))
        return np.array(values, dtype=float)

    def cable_forces(self) -> Dict[str, float]:
        output: Dict[str, float] = {}
        for name, tags in self.cable_segment_tags.items():
            values = []
            for tag in tags:
                try:
                    response = ops.eleResponse(tag, "axialForce")
                    values.append(float(response[0] if isinstance(response, (list, tuple)) else response))
                except Exception:
                    values.append(float("nan"))
            output[name] = float(np.nanmean(values)) if values else float("nan")
        return output

    def sensor_values(self, layout: SensorLayout, previous: Dict[str, List[float]] | None = None, dt: float = 1.0) -> Dict[str, float]:
        del previous, dt
        values: Dict[str, float] = {}
        cable_forces = None
        for sensor in layout.sensors:
            if sensor.kind == "cable_force":
                if cable_forces is None:
                    cable_forces = self.cable_forces()
                values[sensor.name] = cable_forces.get(sensor.target, float("nan"))
            elif sensor.kind in {"disp", "accel"}:
                comp = COMPONENT_INDEX[sensor.component]
                value = ops.nodeDisp(self.node_tags[sensor.target], comp)
                values[sensor.name] = float(value)
            else:
                values[sensor.name] = float("nan")
        return values


def _add_noise_and_dropout(
    sensor_series: Dict[str, np.ndarray],
    scenario: Scenario,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(scenario.seed)
    output: Dict[str, np.ndarray] = {}
    for name, values in sensor_series.items():
        clean = np.array(values, dtype=float)
        scale = np.nanstd(clean)
        if not np.isfinite(scale) or scale < 1.0e-12:
            scale = max(abs(np.nanmean(clean)), 1.0)
        noise_std = scale / (10.0 ** (scenario.noise_snr_db / 20.0))
        noisy = clean + rng.normal(0.0, noise_std, size=clean.shape)
        if scenario.dropout_rate > 0.0:
            mask = rng.random(size=noisy.shape) < scenario.dropout_rate
            noisy[mask] = np.nan
        output[name] = noisy
    return output


def run_scenario(
    cfg: BridgeConfig3D | None = None,
    scenario: Scenario | None = None,
    layout: SensorLayout | None = None,
    n_steps: int = 31,
    include_noise: bool = True,
) -> ScenarioResult:
    cfg = cfg or default_config()
    scenario = scenario or Scenario("intact")
    layout = layout or default_sensor_layout()
    front_positions = np.linspace(-20.0, cfg.total_length + 35.0, n_steps)
    time = (front_positions - front_positions[0]) / max(scenario.speed_mps, 1.0e-6)

    modal_freq = np.array([], dtype=float)
    deck_uz_history: List[np.ndarray] = []
    sensor_history: Dict[str, List[float]] = {sensor.name: [] for sensor in layout.sensors}
    cable_history: Dict[str, List[float]] = {}

    for step, front_x in enumerate(front_positions):
        model = OpenSeesBridge3D(cfg, scenario)
        model.build()
        if step == 0:
            modal_freq = model.modal_frequencies(8)
        ok = model.initialize_service_state()
        if ok != 0:
            raise RuntimeError(f"Service-state analysis failed for scenario {scenario.scenario_id}, step {step}")
        model.apply_vehicle_loads(float(front_x))
        ok = model.analyze_static(steps=1)
        if ok != 0:
            raise RuntimeError(f"Vehicle analysis failed for scenario {scenario.scenario_id}, step {step}")
        deck_uz_history.append(model.deck_vertical_displacements())
        values = model.sensor_values(layout)
        for name, value in values.items():
            sensor_history[name].append(value)
        cables = model.cable_forces()
        if not cable_history:
            cable_history = {name: [] for name in cables}
        for name, value in cables.items():
            cable_history[name].append(value)
        ops.wipe()

    sensors_np = {name: np.array(values, dtype=float) for name, values in sensor_history.items()}
    for sensor in layout.sensors:
        if sensor.kind == "accel" and len(time) >= 3:
            disp = sensors_np[sensor.name]
            vel = np.gradient(disp, time)
            sensors_np[sensor.name] = np.gradient(vel, time)
    if include_noise:
        sensors_np = _add_noise_and_dropout(sensors_np, scenario)
    return ScenarioResult(
        scenario_id=scenario.scenario_id,
        time=np.array(time, dtype=float),
        vehicle_front_x=np.array(front_positions, dtype=float),
        sensors=sensors_np,
        deck_uz=np.vstack(deck_uz_history),
        cable_forces={name: np.array(values, dtype=float) for name, values in cable_history.items()},
        modal_frequencies_hz=modal_freq,
        metadata={
            "speed_mps": scenario.speed_mps,
            "load_scale": scenario.load_scale,
            "lane": scenario.lane,
            "temperature_uniform_c": scenario.temperature_uniform_c,
            "deck_gradient_c": scenario.deck_gradient_c,
            "noise_snr_db": scenario.noise_snr_db,
            "dropout_rate": scenario.dropout_rate,
        },
    )
