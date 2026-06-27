"""
Puente atirantado mas exigente que el caso SCCB original.

Unidades:
    Longitud: m
    Fuerza: kN
    Momento: kN*m
    Rigidez E: kN/m2
    Masa: kN*s2/m2

El modelo es un portico 2D con:
    - tablero continuo de 400 m,
    - dos pilonos,
    - tirantes tipo abanico con pretensado automatico,
    - cargas permanentes, trafico movil, viento, gradiente termico,
      asiento impuesto y analisis modal.

No depende del codigo SCCB original para evitar estados globales obsoletos.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import csv
import json
import math
from typing import Dict, List, Tuple

import numpy as np


G = 9.81


@dataclass(frozen=True)
class DesignVariable:
    name: str
    lower: float
    upper: float
    unit: str
    description: str


@dataclass(frozen=True)
class BridgeDesign:
    deck_depth: float
    deck_side_area: float
    deck_side_inertia: float
    deck_main_area: float
    deck_main_inertia: float
    deck_pylon_area: float
    deck_pylon_inertia: float
    pylon_low_area: float
    pylon_low_inertia: float
    pylon_high_area: float
    pylon_high_inertia: float
    fck_mpa: float
    fyk_mpa: float
    cable_areas: Tuple[float, ...]
    cable_prestress_ratios: Tuple[float, ...]


@dataclass(frozen=True)
class FrameSection:
    name: str
    E: float
    A: float
    I: float
    weight: float
    shear_area: float
    section_modulus: float
    fyd: float


@dataclass(frozen=True)
class CableSection:
    name: str
    E: float
    A: float
    weight: float
    fpu: float


@dataclass(frozen=True)
class Node:
    name: str
    x: float
    y: float


@dataclass
class FrameElement:
    name: str
    ni: str
    nj: str
    section: FrameSection
    role: str


@dataclass
class CableElement:
    name: str
    ni: str
    nj: str
    section: CableSection
    pretension: float


@dataclass
class LoadCase:
    name: str
    F: np.ndarray
    frame_equiv_local: Dict[str, np.ndarray] = field(default_factory=dict)
    prescribed: Dict[int, float] = field(default_factory=dict)
    meta: Dict[str, float] = field(default_factory=dict)

    def copy(self, name: str) -> "LoadCase":
        return LoadCase(
            name=name,
            F=self.F.copy(),
            frame_equiv_local={k: v.copy() for k, v in self.frame_equiv_local.items()},
            prescribed=dict(self.prescribed),
            meta=dict(self.meta),
        )

    def add_case(self, other: "LoadCase") -> None:
        self.F += other.F
        for key, value in other.frame_equiv_local.items():
            if key not in self.frame_equiv_local:
                self.frame_equiv_local[key] = value.copy()
            else:
                self.frame_equiv_local[key] += value
        self.prescribed.update(other.prescribed)
        self.meta.update(other.meta)


class BridgeModel:
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.node_order: List[str] = []
        self.frames: List[FrameElement] = []
        self.cables: List[CableElement] = []
        self.supports: Dict[int, float] = {}
        self.deck_node_names: List[str] = []
        self.deck_element_names: List[str] = []

    @property
    def ndof(self) -> int:
        return 3 * len(self.node_order)

    def add_node(self, name: str, x: float, y: float) -> None:
        if name in self.nodes:
            raise ValueError(f"Node {name} already exists")
        self.nodes[name] = Node(name, float(x), float(y))
        self.node_order.append(name)

    def add_frame(self, name: str, ni: str, nj: str, section: FrameSection, role: str) -> None:
        self.frames.append(FrameElement(name, ni, nj, section, role))
        if role == "deck":
            self.deck_element_names.append(name)

    def add_cable(self, name: str, ni: str, nj: str, section: CableSection, pretension: float) -> None:
        self.cables.append(CableElement(name, ni, nj, section, pretension))

    def node_index(self, node_name: str) -> int:
        return self.node_order.index(node_name)

    def dofs(self, node_name: str) -> List[int]:
        base = 3 * self.node_index(node_name)
        return [base, base + 1, base + 2]

    def dof(self, node_name: str, component: str) -> int:
        offset = {"ux": 0, "uy": 1, "rz": 2}[component]
        return 3 * self.node_index(node_name) + offset

    def fix(self, node_name: str, ux: bool = False, uy: bool = False, rz: bool = False) -> None:
        for component, flag in (("ux", ux), ("uy", uy), ("rz", rz)):
            if flag:
                self.supports[self.dof(node_name, component)] = 0.0

    def length_cos_sin(self, ni: str, nj: str) -> Tuple[float, float, float]:
        a = self.nodes[ni]
        b = self.nodes[nj]
        dx = b.x - a.x
        dy = b.y - a.y
        length = math.hypot(dx, dy)
        if length <= 0:
            raise ValueError(f"Zero length element between {ni} and {nj}")
        return length, dx / length, dy / length

    def frame_transform(self, element: FrameElement) -> np.ndarray:
        _, c, s = self.length_cos_sin(element.ni, element.nj)
        return np.array(
            [
                [c, s, 0, 0, 0, 0],
                [-s, c, 0, 0, 0, 0],
                [0, 0, 1, 0, 0, 0],
                [0, 0, 0, c, s, 0],
                [0, 0, 0, -s, c, 0],
                [0, 0, 0, 0, 0, 1],
            ],
            dtype=float,
        )

    def frame_local_stiffness(self, element: FrameElement) -> np.ndarray:
        L, _, _ = self.length_cos_sin(element.ni, element.nj)
        sec = element.section
        EA_L = sec.E * sec.A / L
        EI = sec.E * sec.I
        k = np.zeros((6, 6), dtype=float)
        k[0, 0] = k[3, 3] = EA_L
        k[0, 3] = k[3, 0] = -EA_L
        k[1, 1] = k[4, 4] = 12 * EI / L**3
        k[1, 4] = k[4, 1] = -12 * EI / L**3
        k[1, 2] = k[2, 1] = 6 * EI / L**2
        k[1, 5] = k[5, 1] = 6 * EI / L**2
        k[4, 2] = k[2, 4] = -6 * EI / L**2
        k[4, 5] = k[5, 4] = -6 * EI / L**2
        k[2, 2] = k[5, 5] = 4 * EI / L
        k[2, 5] = k[5, 2] = 2 * EI / L
        return k

    def frame_local_mass(self, element: FrameElement) -> np.ndarray:
        L, _, _ = self.length_cos_sin(element.ni, element.nj)
        m = element.section.weight / G
        M = np.zeros((6, 6), dtype=float)
        axial = m * L / 6.0 * np.array([[2, 1], [1, 2]], dtype=float)
        M[np.ix_([0, 3], [0, 3])] = axial
        bending = m * L / 420.0 * np.array(
            [
                [156, 22 * L, 54, -13 * L],
                [22 * L, 4 * L**2, 13 * L, -3 * L**2],
                [54, 13 * L, 156, -22 * L],
                [-13 * L, -3 * L**2, -22 * L, 4 * L**2],
            ],
            dtype=float,
        )
        M[np.ix_([1, 2, 4, 5], [1, 2, 4, 5])] = bending
        return M

    def cable_global_stiffness(self, element: CableElement) -> np.ndarray:
        L, c, s = self.length_cos_sin(element.ni, element.nj)
        EA_L = element.section.E * element.section.A / L
        k_material = EA_L * np.array(
            [
                [c * c, c * s, -c * c, -c * s],
                [c * s, s * s, -c * s, -s * s],
                [-c * c, -c * s, c * c, c * s],
                [-c * s, -s * s, c * s, s * s],
            ],
            dtype=float,
        )
        N_L = element.pretension / L
        k_geo = N_L * np.array(
            [
                [s * s, -c * s, -s * s, c * s],
                [-c * s, c * c, c * s, -c * c],
                [-s * s, c * s, s * s, -c * s],
                [c * s, -c * c, -c * s, c * c],
            ],
            dtype=float,
        )
        return k_material + k_geo

    def cable_global_mass(self, element: CableElement) -> np.ndarray:
        L, _, _ = self.length_cos_sin(element.ni, element.nj)
        m_total = element.section.weight * L / G
        return m_total / 6.0 * np.array(
            [[2, 0, 1, 0], [0, 2, 0, 1], [1, 0, 2, 0], [0, 1, 0, 2]],
            dtype=float,
        )

    def cable_initial_internal_force(self, element: CableElement) -> np.ndarray:
        _, c, s = self.length_cos_sin(element.ni, element.nj)
        return element.pretension * np.array([-c, -s, c, s], dtype=float)

    def frame_global_dofs(self, element: FrameElement) -> List[int]:
        return self.dofs(element.ni) + self.dofs(element.nj)

    def cable_global_dofs(self, element: CableElement) -> List[int]:
        i = self.dofs(element.ni)
        j = self.dofs(element.nj)
        return [i[0], i[1], j[0], j[1]]

    def assemble_stiffness_and_mass(self) -> Tuple[np.ndarray, np.ndarray]:
        K = np.zeros((self.ndof, self.ndof), dtype=float)
        M = np.zeros((self.ndof, self.ndof), dtype=float)
        for element in self.frames:
            T = self.frame_transform(element)
            k = T.T @ self.frame_local_stiffness(element) @ T
            m = T.T @ self.frame_local_mass(element) @ T
            dofs = self.frame_global_dofs(element)
            K[np.ix_(dofs, dofs)] += k
            M[np.ix_(dofs, dofs)] += m
        for element in self.cables:
            k = self.cable_global_stiffness(element)
            m = self.cable_global_mass(element)
            dofs = self.cable_global_dofs(element)
            K[np.ix_(dofs, dofs)] += k
            M[np.ix_(dofs, dofs)] += m
        # Small rotational inertia regularization for numerically clean modal extraction.
        for idx in range(2, self.ndof, 3):
            M[idx, idx] += 1.0e-5
        return K, M

    def empty_case(self, name: str) -> LoadCase:
        return LoadCase(name=name, F=np.zeros(self.ndof, dtype=float))

    def add_frame_local_load(self, case: LoadCase, element: FrameElement, f_local: np.ndarray) -> None:
        T = self.frame_transform(element)
        dofs = self.frame_global_dofs(element)
        case.F[dofs] += T.T @ f_local
        if element.name not in case.frame_equiv_local:
            case.frame_equiv_local[element.name] = np.zeros(6, dtype=float)
        case.frame_equiv_local[element.name] += f_local

    def add_uniform_global_load(
        self,
        case: LoadCase,
        element: FrameElement,
        qx_global: float = 0.0,
        qy_global: float = 0.0,
    ) -> None:
        L, c, s = self.length_cos_sin(element.ni, element.nj)
        qx_local = c * qx_global + s * qy_global
        qy_local = -s * qx_global + c * qy_global
        f_local = np.array(
            [
                qx_local * L / 2.0,
                qy_local * L / 2.0,
                qy_local * L**2 / 12.0,
                qx_local * L / 2.0,
                qy_local * L / 2.0,
                -qy_local * L**2 / 12.0,
            ],
            dtype=float,
        )
        self.add_frame_local_load(case, element, f_local)

    def add_point_global_load_on_frame(
        self,
        case: LoadCase,
        element: FrameElement,
        x_global: float,
        px_global: float = 0.0,
        py_global: float = 0.0,
    ) -> None:
        L, c, s = self.length_cos_sin(element.ni, element.nj)
        xi = (x_global - self.nodes[element.ni].x) / (self.nodes[element.nj].x - self.nodes[element.ni].x)
        xi = float(np.clip(xi, 0.0, 1.0))
        px_local = c * px_global + s * py_global
        py_local = -s * px_global + c * py_global
        N1 = 1.0 - xi
        N2 = xi
        H1 = 1 - 3 * xi**2 + 2 * xi**3
        H2 = L * (xi - 2 * xi**2 + xi**3)
        H3 = 3 * xi**2 - 2 * xi**3
        H4 = L * (-xi**2 + xi**3)
        f_local = np.array(
            [px_local * N1, py_local * H1, py_local * H2, px_local * N2, py_local * H3, py_local * H4],
            dtype=float,
        )
        self.add_frame_local_load(case, element, f_local)

    def add_partial_uniform_vertical_on_deck(
        self,
        case: LoadCase,
        x_start: float,
        x_end: float,
        qy_global: float,
    ) -> None:
        if x_end <= x_start:
            return
        gauss_points = np.array([-math.sqrt(3 / 5), 0.0, math.sqrt(3 / 5)], dtype=float)
        gauss_weights = np.array([5 / 9, 8 / 9, 5 / 9], dtype=float)
        for element in self.frames:
            if element.role != "deck":
                continue
            x1 = self.nodes[element.ni].x
            x2 = self.nodes[element.nj].x
            a = max(x_start, min(x1, x2))
            b = min(x_end, max(x1, x2))
            if b <= a:
                continue
            L, c, s = self.length_cos_sin(element.ni, element.nj)
            f_local = np.zeros(6, dtype=float)
            jac = (b - a) / 2.0
            mid = (a + b) / 2.0
            for point, weight in zip(gauss_points, gauss_weights):
                x = mid + jac * point
                xi = (x - x1) / (x2 - x1)
                H1 = 1 - 3 * xi**2 + 2 * xi**3
                H2 = L * (xi - 2 * xi**2 + xi**3)
                H3 = 3 * xi**2 - 2 * xi**3
                H4 = L * (-xi**2 + xi**3)
                qy_local = c * qy_global
                f_local += weight * jac * np.array([0, qy_local * H1, qy_local * H2, 0, qy_local * H3, qy_local * H4])
            self.add_frame_local_load(case, element, f_local)

    def add_temperature_gradient_on_deck(self, case: LoadCase, delta_t: float, alpha: float, deck_depth: float) -> None:
        for element in self.frames:
            if element.role != "deck":
                continue
            sec = element.section
            curvature = alpha * delta_t / deck_depth
            moment = sec.E * sec.I * curvature
            f_local = np.array([0, 0, -moment, 0, 0, moment], dtype=float)
            self.add_frame_local_load(case, element, f_local)

    def add_cable_prestress(self, case: LoadCase) -> None:
        for element in self.cables:
            dofs = self.cable_global_dofs(element)
            case.F[dofs] -= self.cable_initial_internal_force(element)

    def add_cable_self_weight(self, case: LoadCase) -> None:
        for element in self.cables:
            L, _, _ = self.length_cos_sin(element.ni, element.nj)
            w = element.section.weight * L
            case.F[self.dof(element.ni, "uy")] -= w / 2.0
            case.F[self.dof(element.nj, "uy")] -= w / 2.0

    def deck_element_at_x(self, x: float) -> FrameElement | None:
        for element in self.frames:
            if element.role != "deck":
                continue
            x1 = self.nodes[element.ni].x
            x2 = self.nodes[element.nj].x
            if min(x1, x2) - 1.0e-9 <= x <= max(x1, x2) + 1.0e-9:
                return element
        return None

    def solve(self, K: np.ndarray, case: LoadCase) -> Tuple[np.ndarray, np.ndarray]:
        prescribed = dict(self.supports)
        prescribed.update(case.prescribed)
        known = np.array(sorted(prescribed.keys()), dtype=int)
        free = np.array([i for i in range(self.ndof) if i not in prescribed], dtype=int)
        d = np.zeros(self.ndof, dtype=float)
        if len(known):
            d[known] = np.array([prescribed[int(i)] for i in known], dtype=float)
        rhs = case.F[free] - K[np.ix_(free, known)] @ d[known]
        d[free] = np.linalg.solve(K[np.ix_(free, free)], rhs)
        reactions = K @ d - case.F
        return d, reactions

    def frame_end_forces_local(self, displacements: np.ndarray, case: LoadCase) -> Dict[str, np.ndarray]:
        output: Dict[str, np.ndarray] = {}
        for element in self.frames:
            dofs = self.frame_global_dofs(element)
            T = self.frame_transform(element)
            d_local = T @ displacements[dofs]
            f_load = case.frame_equiv_local.get(element.name, np.zeros(6, dtype=float))
            output[element.name] = self.frame_local_stiffness(element) @ d_local - f_load
        return output

    def cable_forces(self, displacements: np.ndarray) -> Dict[str, float]:
        output: Dict[str, float] = {}
        for element in self.cables:
            L, c, s = self.length_cos_sin(element.ni, element.nj)
            dofs = self.cable_global_dofs(element)
            u = displacements[dofs]
            axial_delta = np.array([-c, -s, c, s], dtype=float) @ u
            output[element.name] = element.pretension + element.section.E * element.section.A / L * axial_delta
        return output

    def modal_frequencies(self, K: np.ndarray, M: np.ndarray, modes: int = 6) -> List[float]:
        free = np.array([i for i in range(self.ndof) if i not in self.supports], dtype=int)
        Kff = K[np.ix_(free, free)]
        Mff = M[np.ix_(free, free)]
        Mff = Mff + np.eye(len(free)) * 1.0e-8
        eigvals = np.linalg.eigvals(np.linalg.solve(Mff, Kff))
        eigvals = np.real(eigvals[np.isreal(eigvals)])
        eigvals = eigvals[eigvals > 1.0e-7]
        eigvals.sort()
        return [float(math.sqrt(v) / (2 * math.pi)) for v in eigvals[:modes]]


def nearest_discrete_area(required: float) -> float:
    areas = np.array([0.0045, 0.0055, 0.0065, 0.0075, 0.0090, 0.0110, 0.0130, 0.0150])
    valid = areas[areas >= required]
    return float(valid[0] if len(valid) else areas[-1])


CABLE_ANCHORS: Tuple[Tuple[str, str], ...] = (
    ("P1_85", "D02"),
    ("P1_85", "D04"),
    ("P1_85", "D06"),
    ("P1_85", "D08"),
    ("P1_85", "D12"),
    ("P1_85", "D14"),
    ("P1_85", "D16"),
    ("P1_85", "D18"),
    ("P1_85", "D20"),
    ("P2_85", "D20"),
    ("P2_85", "D22"),
    ("P2_85", "D24"),
    ("P2_85", "D26"),
    ("P2_85", "D28"),
    ("P2_85", "D32"),
    ("P2_85", "D34"),
    ("P2_85", "D36"),
    ("P2_85", "D38"),
)


def design_variable_metadata() -> List[DesignVariable]:
    variables = [
        DesignVariable("deck_depth", 3.50, 5.80, "m", "Canto estructural equivalente del tablero"),
        DesignVariable("deck_side_area", 1.20, 2.40, "m2", "Area acero equivalente del tablero lateral"),
        DesignVariable("deck_side_inertia", 24.0, 65.0, "m4", "Inercia del tablero lateral"),
        DesignVariable("deck_main_area", 1.30, 2.70, "m2", "Area acero equivalente del vano principal"),
        DesignVariable("deck_main_inertia", 30.0, 85.0, "m4", "Inercia del vano principal"),
        DesignVariable("deck_pylon_area", 1.60, 3.20, "m2", "Area acero equivalente junto a pilonos"),
        DesignVariable("deck_pylon_inertia", 40.0, 115.0, "m4", "Inercia junto a pilonos"),
        DesignVariable("pylon_low_area", 7.50, 16.0, "m2", "Area de pilono inferior"),
        DesignVariable("pylon_low_inertia", 55.0, 150.0, "m4", "Inercia de pilono inferior"),
        DesignVariable("pylon_high_area", 5.00, 12.0, "m2", "Area de pilono superior"),
        DesignVariable("pylon_high_inertia", 32.0, 95.0, "m4", "Inercia de pilono superior"),
        DesignVariable("fck_mpa", 35.0, 55.0, "MPa", "Resistencia caracteristica del hormigon"),
        DesignVariable("fyk_mpa", 355.0, 460.0, "MPa", "Limite elastico del acero estructural"),
    ]
    for i, (tower, anchor) in enumerate(CABLE_ANCHORS, start=1):
        variables.append(
            DesignVariable(
                f"cable_{i:02d}_area",
                0.0045,
                0.0180,
                "m2",
                f"Area del tirante {tower}-{anchor}",
            )
        )
    for i, (tower, anchor) in enumerate(CABLE_ANCHORS, start=1):
        variables.append(
            DesignVariable(
                f"cable_{i:02d}_prestress_ratio",
                0.20,
                0.45,
                "fpu",
                f"Pretensado inicial como fraccion de fpu del tirante {tower}-{anchor}",
            )
        )
    return variables


def _default_cable_design() -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    probe = BridgeModel()
    for i in range(41):
        probe.add_node(f"D{i:02d}", 10.0 * i, 0.0)
    probe.add_node("P1_85", 100.0, 85.0)
    probe.add_node("P2_85", 300.0, 85.0)

    fpu_cable = 1860.0e3
    deck_g = 175.0
    target_stress = 0.36 * fpu_cable
    areas: List[float] = []
    ratios: List[float] = []
    for tower_node, anchor in CABLE_ANCHORS:
        _, _, s = probe.length_cos_sin(tower_node, anchor)
        vertical_share = 0.64 * deck_g * 20.0
        tension = vertical_share / max(abs(s), 0.20)
        area = nearest_discrete_area(tension / target_stress)
        areas.append(area)
        ratios.append(tension / (fpu_cable * area))
    return tuple(areas), tuple(ratios)


def default_design() -> BridgeDesign:
    cable_areas, cable_ratios = _default_cable_design()
    return BridgeDesign(
        deck_depth=4.70,
        deck_side_area=1.65,
        deck_side_inertia=34.0,
        deck_main_area=1.80,
        deck_main_inertia=42.0,
        deck_pylon_area=2.05,
        deck_pylon_inertia=58.0,
        pylon_low_area=12.0,
        pylon_low_inertia=95.0,
        pylon_high_area=8.0,
        pylon_high_inertia=52.0,
        fck_mpa=48.0,
        fyk_mpa=355.0,
        cable_areas=cable_areas,
        cable_prestress_ratios=cable_ratios,
    )


def design_to_vector(design: BridgeDesign) -> List[float]:
    return [
        design.deck_depth,
        design.deck_side_area,
        design.deck_side_inertia,
        design.deck_main_area,
        design.deck_main_inertia,
        design.deck_pylon_area,
        design.deck_pylon_inertia,
        design.pylon_low_area,
        design.pylon_low_inertia,
        design.pylon_high_area,
        design.pylon_high_inertia,
        design.fck_mpa,
        design.fyk_mpa,
        *design.cable_areas,
        *design.cable_prestress_ratios,
    ]


def design_from_vector(vector: List[float] | np.ndarray) -> BridgeDesign:
    x = [float(v) for v in vector]
    expected = len(design_variable_metadata())
    if len(x) != expected:
        raise ValueError(f"Expected {expected} design variables, got {len(x)}")
    n_cables = len(CABLE_ANCHORS)
    return BridgeDesign(
        deck_depth=x[0],
        deck_side_area=x[1],
        deck_side_inertia=x[2],
        deck_main_area=x[3],
        deck_main_inertia=x[4],
        deck_pylon_area=x[5],
        deck_pylon_inertia=x[6],
        pylon_low_area=x[7],
        pylon_low_inertia=x[8],
        pylon_high_area=x[9],
        pylon_high_inertia=x[10],
        fck_mpa=x[11],
        fyk_mpa=x[12],
        cable_areas=tuple(x[13 : 13 + n_cables]),
        cable_prestress_ratios=tuple(x[13 + n_cables : 13 + 2 * n_cables]),
    )


def build_bridge(design: BridgeDesign | None = None) -> BridgeModel:
    design = design or default_design()
    model = BridgeModel()

    steel_E = 210.0e6
    concrete_E = 22.0e6 * ((design.fck_mpa + 8.0) / 10.0) ** 0.3
    cable_E = 195.0e6
    fyd_deck = design.fyk_mpa * 1.0e3 / 1.05
    fcd_pylon = design.fck_mpa * 1.0e3 / 1.50
    fpu_cable = 1860.0e3

    def deck_section(name: str, area: float, inertia: float, extra_dead_load: float) -> FrameSection:
        weight = 78.5 * area + extra_dead_load
        return FrameSection(name, steel_E, area, inertia, weight, 0.58 * area, inertia / (design.deck_depth / 2), fyd_deck)

    def pylon_section(name: str, area: float, inertia: float) -> FrameSection:
        return FrameSection(name, concrete_E, area, inertia, 25.0 * area, 0.75 * area, inertia / math.sqrt(area), fcd_pylon)

    deck_side = deck_section("cajon_lateral", design.deck_side_area, design.deck_side_inertia, 16.0)
    deck_main = deck_section("cajon_principal", design.deck_main_area, design.deck_main_inertia, 24.0)
    deck_pylon = deck_section("cajon_reforzado_pilono", design.deck_pylon_area, design.deck_pylon_inertia, 28.0)
    pylon_low = pylon_section("pilono_inferior", design.pylon_low_area, design.pylon_low_inertia)
    pylon_high = pylon_section("pilono_superior", design.pylon_high_area, design.pylon_high_inertia)

    for i in range(41):
        x = 10.0 * i
        name = f"D{i:02d}"
        model.add_node(name, x, 0.0)
        model.deck_node_names.append(name)

    for tower, x, deck_index in (("P1", 100.0, 10), ("P2", 300.0, 30)):
        model.add_node(f"{tower}_B", x, -30.0)
        model.add_node(f"{tower}_25", x, 25.0)
        model.add_node(f"{tower}_55", x, 55.0)
        model.add_node(f"{tower}_85", x, 85.0)
        deck_node = f"D{deck_index:02d}"
        model.add_frame(f"{tower}_base", f"{tower}_B", deck_node, pylon_low, "pylon")
        model.add_frame(f"{tower}_s1", deck_node, f"{tower}_25", pylon_low, "pylon")
        model.add_frame(f"{tower}_s2", f"{tower}_25", f"{tower}_55", pylon_high, "pylon")
        model.add_frame(f"{tower}_s3", f"{tower}_55", f"{tower}_85", pylon_high, "pylon")

    for i in range(40):
        x_mid = 10.0 * i + 5.0
        if 80.0 <= x_mid <= 120.0 or 280.0 <= x_mid <= 320.0:
            sec = deck_pylon
        elif 100.0 < x_mid < 300.0:
            sec = deck_main
        else:
            sec = deck_side
        model.add_frame(f"Tablero_{i:02d}", f"D{i:02d}", f"D{i + 1:02d}", sec, "deck")

    for index, (tower_node, anchor) in enumerate(CABLE_ANCHORS):
        area = design.cable_areas[index]
        ratio = design.cable_prestress_ratios[index]
        tension = ratio * fpu_cable * area
        cable_sec = CableSection(f"tirante_A{area:.4f}", cable_E, area, 78.5 * area, fpu_cable)
        model.add_cable(f"T_{tower_node}_{anchor}", tower_node, anchor, cable_sec, tension)

    model.fix("P1_B", ux=True, uy=True, rz=True)
    model.fix("P2_B", ux=True, uy=True, rz=True)
    model.fix("D00", ux=True, uy=True)
    model.fix("D40", uy=True)
    return model


def permanent_case(model: BridgeModel) -> LoadCase:
    case = model.empty_case("G_P0")
    for element in model.frames:
        if element.role == "deck":
            model.add_uniform_global_load(case, element, qy_global=-element.section.weight)
        elif element.role == "pylon":
            model.add_uniform_global_load(case, element, qy_global=-element.section.weight)
    model.add_cable_self_weight(case)
    model.add_cable_prestress(case)
    return case


def wind_case(model: BridgeModel) -> LoadCase:
    case = model.empty_case("W_transversal_equivalente")
    for element in model.frames:
        if element.role == "deck":
            model.add_uniform_global_load(case, element, qx_global=8.0)
        elif element.role == "pylon":
            model.add_uniform_global_load(case, element, qx_global=16.0)
    return case


def thermal_case(model: BridgeModel, delta_t: float) -> LoadCase:
    case = model.empty_case(f"TG_{delta_t:+.0f}C")
    model.add_temperature_gradient_on_deck(case, delta_t=delta_t, alpha=1.2e-5, deck_depth=4.70)
    return case


def settlement_case(model: BridgeModel) -> LoadCase:
    case = model.empty_case("AS_pilono_derecho_20mm")
    case.prescribed[model.dof("P2_B", "uy")] = -0.020
    return case


def traffic_case(model: BridgeModel, front_x: float) -> LoadCase:
    case = model.empty_case(f"TR_x_{front_x:06.2f}")
    dynamic_factor = 1.25
    axle_offsets = np.array([0.0, 1.5, 3.0, 6.2, 7.7, 9.2, 13.0, 14.5, 16.0])
    axle_loads = dynamic_factor * np.array([180, 180, 220, 220, 240, 240, 210, 210, 180], dtype=float)
    torsion = 0.0
    eccentricity = 5.40
    for offset, load in zip(axle_offsets, axle_loads):
        x = front_x - offset
        if 0.0 <= x <= 400.0:
            element = model.deck_element_at_x(x)
            if element is not None:
                model.add_point_global_load_on_frame(case, element, x_global=x, py_global=-float(load))
                torsion += float(load) * eccentricity
    loaded_start = max(0.0, front_x - 60.0)
    loaded_end = min(400.0, front_x)
    q_lane = dynamic_factor * 48.0
    model.add_partial_uniform_vertical_on_deck(case, loaded_start, loaded_end, qy_global=-q_lane)
    torsion += max(0.0, loaded_end - loaded_start) * q_lane * eccentricity
    case.meta["traffic_torsion_input_kNm"] = torsion
    return case


def combine_cases(name: str, base: LoadCase, *others: LoadCase) -> LoadCase:
    case = base.copy(name)
    for other in others:
        case.add_case(other)
    return case


def scaled_case(case: LoadCase, factor: float, name: str | None = None) -> LoadCase:
    output = case.copy(name or f"{factor:.2f}_{case.name}")
    output.F *= factor
    for key in list(output.frame_equiv_local):
        output.frame_equiv_local[key] *= factor
    for key in list(output.meta):
        if isinstance(output.meta[key], (int, float)):
            output.meta[key] *= factor
    return output


def summarize_frame_utilization(
    model: BridgeModel,
    forces: Dict[str, np.ndarray],
    role: str,
) -> Tuple[float, str]:
    worst = 0.0
    worst_element = ""
    for element in model.frames:
        if element.role != role:
            continue
        f = forces[element.name]
        sec = element.section
        N = max(abs(f[0]), abs(f[3]))
        V = max(abs(f[1]), abs(f[4]))
        M = max(abs(f[2]), abs(f[5]))
        normal = N / sec.A + M / sec.section_modulus
        shear = V / max(sec.shear_area, 1.0e-9)
        util = max(normal / sec.fyd, shear / (0.58 * sec.fyd))
        if util > worst:
            worst = float(util)
            worst_element = element.name
    return worst, worst_element


def summarize_cable_utilization(model: BridgeModel, cable_forces: Dict[str, float]) -> Tuple[float, str, float]:
    worst = 0.0
    worst_element = ""
    worst_force = 0.0
    for element in model.cables:
        force = max(cable_forces[element.name], 0.0)
        stress = force / element.section.A
        util = stress / (0.45 * element.section.fpu)
        if util > worst:
            worst = float(util)
            worst_element = element.name
            worst_force = float(force)
    return worst, worst_element, worst_force


def estimate_quantities(model: BridgeModel) -> Dict[str, float]:
    deck_steel_volume = 0.0
    pylon_concrete_volume = 0.0
    cable_steel_volume = 0.0
    for element in model.frames:
        L, _, _ = model.length_cos_sin(element.ni, element.nj)
        if element.role == "deck":
            deck_steel_volume += element.section.A * L
        elif element.role == "pylon":
            pylon_concrete_volume += element.section.A * L
    for element in model.cables:
        L, _, _ = model.length_cos_sin(element.ni, element.nj)
        cable_steel_volume += element.section.A * L
    slab_concrete_volume = 16.0 * 0.28 * 400.0
    steel_kg = (deck_steel_volume + cable_steel_volume) * 7850.0
    cable_kg = cable_steel_volume * 7850.0
    concrete_m3 = pylon_concrete_volume + slab_concrete_volume
    return {
        "deck_steel_volume_m3": deck_steel_volume,
        "cable_steel_volume_m3": cable_steel_volume,
        "pylon_concrete_volume_m3": pylon_concrete_volume,
        "slab_concrete_volume_m3": slab_concrete_volume,
        "total_concrete_volume_m3": concrete_m3,
        "steel_kg": steel_kg,
        "cable_kg": cable_kg,
    }


def objective_functions(quantities: Dict[str, float], max_utilization: float, deflection_ratio: float) -> Dict[str, float]:
    steel_without_cables = quantities["steel_kg"] - quantities["cable_kg"]
    cost_proxy = (
        2.40 * steel_without_cables
        + 4.50 * quantities["cable_kg"]
        + 180.0 * quantities["total_concrete_volume_m3"]
    )
    co2_proxy = (
        1.90 * steel_without_cables
        + 2.30 * quantities["cable_kg"]
        + 310.0 * quantities["total_concrete_volume_m3"]
    )
    return {
        "cost_proxy_eur": float(cost_proxy),
        "co2_proxy_kg": float(co2_proxy),
        "steel_kg": float(quantities["steel_kg"]),
        "max_structural_utilization": float(max_utilization),
        "service_deflection_ratio": float(deflection_ratio),
    }


def normalized_constraints(summary: Dict[str, object]) -> Dict[str, float]:
    service = summary["service_envelope"]
    combos = summary["selected_combinations"]
    fatigue = summary["fatigue"]
    dynamics = summary["modal_frequencies_Hz"]
    drift = summary["pylon_drift"]

    max_deck_uls = max(item["deck_utilization"] for item in combos)
    max_pylon_uls = max(item["pylon_utilization"] for item in combos)
    max_cable_uls = max(item["cable_utilization"] for item in combos)
    deflection_ratio = abs(service["worst_downward_deflection_m"]) / service["limit_L400_main_span_m"]
    f1 = dynamics[0] if dynamics else 0.0

    return {
        "g_ELU_deck_flex_shear_interaction": float(max_deck_uls - 1.0),
        "g_ELU_pylon_normal_bending": float(max_pylon_uls - 1.0),
        "g_ELU_cable_stress": float(max_cable_uls - 1.0),
        "g_ELS_deck_stress": float(service["worst_deck_utilization"] - 1.0),
        "g_ELS_cable_stress_0_45fpu": float(service["worst_cable_utilization"] - 1.0),
        "g_ELS_deflection_L_400": float(deflection_ratio - 1.0),
        "g_fatigue_cable_delta_sigma_0_15fpu": float(fatigue["worst_cable_stress_range_ratio"] / 0.15 - 1.0),
        "g_no_cable_slack_min_0_02fpu": float(0.02 - fatigue["minimum_cable_stress_ratio"]),
        "g_modal_frequency_min_1Hz": float(1.0 - f1),
        "g_pylon_top_drift_H_500": float(drift["max_top_drift_m"] / drift["limit_H_500_m"] - 1.0),
    }


def run_analysis(
    output_dir: Path | None = None,
    design: BridgeDesign | None = None,
    write_files: bool = True,
) -> Dict[str, object]:
    if output_dir is None:
        output_dir = Path(__file__).resolve().parent / "resultados"
    if write_files:
        output_dir.mkdir(parents=True, exist_ok=True)
    model = build_bridge(design)
    K, M = model.assemble_stiffness_and_mass()

    G_case = permanent_case(model)
    W_case = wind_case(model)
    TG_hot = thermal_case(model, +15.0)
    TG_cold = thermal_case(model, -12.0)
    AS_case = settlement_case(model)

    traffic_fronts = np.arange(-5.0, 421.0, 5.0)
    node_x = np.array([model.nodes[n].x for n in model.deck_node_names], dtype=float)
    env_uy_min = np.full(len(model.deck_node_names), np.inf)
    env_uy_max = np.full(len(model.deck_node_names), -np.inf)
    env_M_abs = {element.name: 0.0 for element in model.frames if element.role == "deck"}
    env_V_abs = {element.name: 0.0 for element in model.frames if element.role == "deck"}

    worst_deflection = (0.0, "", 0.0)
    worst_deck = (0.0, "")
    worst_cable = (0.0, "", 0.0)
    cable_force_max = {element.name: -np.inf for element in model.cables}
    cable_force_min = {element.name: np.inf for element in model.cables}
    cable_area = {element.name: element.section.A for element in model.cables}
    cable_fpu = {element.name: element.section.fpu for element in model.cables}
    worst_torsion = 0.0
    best_case_name = ""

    for front in traffic_fronts:
        TR = traffic_case(model, float(front))
        combo = combine_cases(f"ELS_G_TR_{front:06.2f}", G_case, TR)
        d, _ = model.solve(K, combo)
        forces = model.frame_end_forces_local(d, combo)
        cable_forces = model.cable_forces(d)
        for cable_name, force in cable_forces.items():
            cable_force_max[cable_name] = max(cable_force_max[cable_name], force)
            cable_force_min[cable_name] = min(cable_force_min[cable_name], force)
        uy = np.array([d[model.dof(n, "uy")] for n in model.deck_node_names], dtype=float)
        env_uy_min = np.minimum(env_uy_min, uy)
        env_uy_max = np.maximum(env_uy_max, uy)
        min_idx = int(np.argmin(uy))
        if uy[min_idx] < worst_deflection[0]:
            worst_deflection = (float(uy[min_idx]), model.deck_node_names[min_idx], float(front))
            best_case_name = combo.name
        for element in model.frames:
            if element.role != "deck":
                continue
            f = forces[element.name]
            env_M_abs[element.name] = max(env_M_abs[element.name], float(np.max(np.abs([f[2], f[5]]))))
            env_V_abs[element.name] = max(env_V_abs[element.name], float(np.max(np.abs([f[1], f[4]]))))
        deck_util = summarize_frame_utilization(model, forces, "deck")
        cable_util = summarize_cable_utilization(model, cable_forces)
        if deck_util[0] > worst_deck[0]:
            worst_deck = deck_util
        if cable_util[0] > worst_cable[0]:
            worst_cable = cable_util
        worst_torsion = max(worst_torsion, TR.meta["traffic_torsion_input_kNm"])

    elu_cases = [
        combine_cases(
            "ELU_1_35G_1_50TR_max",
            scaled_case(G_case, 1.35),
            scaled_case(traffic_case(model, worst_deflection[2]), 1.50),
        ),
        combine_cases("ELU_1_35G_1_50W", scaled_case(G_case, 1.35), scaled_case(W_case, 1.50)),
        combine_cases("ELU_1_35G_1_50TG_hot", scaled_case(G_case, 1.35), scaled_case(TG_hot, 1.50)),
        combine_cases("ELU_1_35G_1_50TG_cold", scaled_case(G_case, 1.35), scaled_case(TG_cold, 1.50)),
        combine_cases("ELS_G_AS", G_case, AS_case),
    ]

    combo_results = []
    max_pylon_top_drift = 0.0
    for case in elu_cases:
        d, reactions = model.solve(K, case)
        forces = model.frame_end_forces_local(d, case)
        cables = model.cable_forces(d)
        deck_util = summarize_frame_utilization(model, forces, "deck")
        pylon_util = summarize_frame_utilization(model, forces, "pylon")
        cable_util = summarize_cable_utilization(model, cables)
        pylon_top_drift = max(abs(d[model.dof("P1_85", "ux")]), abs(d[model.dof("P2_85", "ux")]))
        max_pylon_top_drift = max(max_pylon_top_drift, float(pylon_top_drift))
        max_down = min(d[model.dof(n, "uy")] for n in model.deck_node_names)
        combo_results.append(
            {
                "case": case.name,
                "max_downward_uy_m": float(max_down),
                "deck_utilization": deck_util[0],
                "deck_worst_element": deck_util[1],
                "pylon_utilization": pylon_util[0],
                "pylon_worst_element": pylon_util[1],
                "cable_utilization": cable_util[0],
                "cable_worst_element": cable_util[1],
                "cable_worst_force_kN": cable_util[2],
                "max_support_reaction_kN": float(np.max(np.abs(reactions[list(model.supports.keys())]))),
            }
        )

    frequencies = model.modal_frequencies(K, M, modes=6)

    envelope_csv = output_dir / "envolvente_tablero.csv"
    element_csv = output_dir / "envolvente_elementos_tablero.csv"
    if write_files:
        with envelope_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["node", "x_m", "uy_min_m", "uy_max_m"])
            for node, x, uy_min, uy_max in zip(model.deck_node_names, node_x, env_uy_min, env_uy_max):
                writer.writerow([node, f"{x:.3f}", f"{uy_min:.8f}", f"{uy_max:.8f}"])

        with element_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(["element", "x_i_m", "x_j_m", "M_abs_max_kNm", "V_abs_max_kN"])
            for element in model.frames:
                if element.role != "deck":
                    continue
                writer.writerow(
                    [
                        element.name,
                        f"{model.nodes[element.ni].x:.3f}",
                        f"{model.nodes[element.nj].x:.3f}",
                        f"{env_M_abs[element.name]:.3f}",
                        f"{env_V_abs[element.name]:.3f}",
                    ]
                )

    worst_cable_range_ratio = 0.0
    minimum_cable_stress_ratio = np.inf
    worst_fatigue_cable = ""
    for cable_name in cable_force_max:
        stress_range_ratio = (cable_force_max[cable_name] - cable_force_min[cable_name]) / (
            cable_fpu[cable_name] * cable_area[cable_name]
        )
        stress_min_ratio = cable_force_min[cable_name] / (cable_fpu[cable_name] * cable_area[cable_name])
        if stress_range_ratio > worst_cable_range_ratio:
            worst_cable_range_ratio = float(stress_range_ratio)
            worst_fatigue_cable = cable_name
        minimum_cable_stress_ratio = min(minimum_cable_stress_ratio, float(stress_min_ratio))

    quantities = estimate_quantities(model)
    max_utilization = max(
        max(item["deck_utilization"] for item in combo_results),
        max(item["pylon_utilization"] for item in combo_results),
        max(item["cable_utilization"] for item in combo_results),
    )
    service_deflection_ratio = abs(worst_deflection[0]) / (200.0 / 400.0)
    objectives = objective_functions(quantities, max_utilization, service_deflection_ratio)

    summary = {
        "bridge": {
            "type": "puente_atirantado_2D",
            "total_length_m": 400.0,
            "main_span_m": 200.0,
            "side_spans_m": [100.0, 100.0],
            "deck_nodes": len(model.deck_node_names),
            "frame_elements": len(model.frames),
            "cables": len(model.cables),
            "dofs": model.ndof,
        },
        "design_vector": {
            "count": len(design_variable_metadata()),
            "variables": [variable.__dict__ for variable in design_variable_metadata()],
            "x": design_to_vector(design or default_design()),
        },
        "objectives": objectives,
        "quantities": quantities,
        "traffic_model": {
            "front_positions_evaluated": len(traffic_fronts),
            "position_step_m": 5.0,
            "convoy_axles": 9,
            "dynamic_amplification": 1.25,
            "lane_udl_kN_per_m": 60.0,
            "max_torsion_input_kNm": worst_torsion,
        },
        "service_envelope": {
            "worst_downward_deflection_m": worst_deflection[0],
            "worst_deflection_node": worst_deflection[1],
            "traffic_front_x_m": worst_deflection[2],
            "case": best_case_name,
            "limit_L400_main_span_m": 200.0 / 400.0,
            "worst_deck_utilization": worst_deck[0],
            "worst_deck_element": worst_deck[1],
            "worst_cable_utilization": worst_cable[0],
            "worst_cable": worst_cable[1],
            "worst_cable_force_kN": worst_cable[2],
        },
        "fatigue": {
            "worst_cable": worst_fatigue_cable,
            "worst_cable_stress_range_ratio": worst_cable_range_ratio,
            "minimum_cable_stress_ratio": float(minimum_cable_stress_ratio),
        },
        "pylon_drift": {
            "max_top_drift_m": max_pylon_top_drift,
            "limit_H_500_m": 115.0 / 500.0,
        },
        "modal_frequencies_Hz": frequencies,
        "selected_combinations": combo_results,
        "output_files": {
            "deck_node_envelope": str(envelope_csv),
            "deck_element_envelope": str(element_csv),
        },
    }
    summary["constraints"] = normalized_constraints(summary)

    if write_files:
        summary_path = output_dir / "resultados_puente_atirantado.json"
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_design_vector(vector: List[float] | np.ndarray) -> Dict[str, object]:
    """Interface para algoritmos de optimizacion.

    Entrada:
        vector: lista de 49 variables en el orden de design_variable_metadata().

    Salida:
        dict con objetivos a minimizar y restricciones normalizadas g(x) <= 0.
    """
    design = design_from_vector(vector)
    summary = run_analysis(design=design, write_files=False)
    return {
        "objectives": summary["objectives"],
        "constraints": summary["constraints"],
        "feasible": all(value <= 0.0 for value in summary["constraints"].values()),
        "summary": {
            "worst_downward_deflection_m": summary["service_envelope"]["worst_downward_deflection_m"],
            "first_frequency_hz": summary["modal_frequencies_Hz"][0],
            "max_constraint": max(summary["constraints"].values()),
            "max_structural_utilization": summary["objectives"]["max_structural_utilization"],
        },
    }


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "resultados"
    summary = run_analysis(output_dir)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
