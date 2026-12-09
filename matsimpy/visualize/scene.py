"""The data the web viewer draws: atoms, element styles, bonds and the cell.

:func:`scene` turns a :class:`~matsimpy.core.Crystal` or
:class:`~matsimpy.core.Molecule` into a JSON-ready dict. The browser only draws
it; every bond is decided here, so the rules are testable in Python.

Bonds are a display aid, not a chemical analysis. Two atoms are bonded when
``0.4 < d <= 1.15 * (r_i + r_j)`` with ``r`` the covalent radius (Cordero et al.,
*Dalton Trans.* 2008, 2832), unless both atoms are metals. For a crystal the
search includes periodic images along its periodic axes.
"""

from typing import Any, Dict, List, Union

import numpy as np

from ..analysis.neighbors import find_points_in_spheres
from ..core import Crystal, Element, Molecule

#: Bond when the distance is at most this factor times the sum of covalent radii.
BOND_TOLERANCE = 1.15
#: Pairs closer than this (angstrom) are overlapping atoms, not bonds.
MIN_BOND_LENGTH = 0.4

# Covalent radii in angstrom, Cordero et al. 2008 (C sp3; Mn, Fe, Co low spin).
COVALENT_RADII = {
    "H": 0.31, "He": 0.28, "Li": 1.28, "Be": 0.96, "B": 0.84, "C": 0.76, "N": 0.71, "O": 0.66,
    "F": 0.57, "Ne": 0.58, "Na": 1.66, "Mg": 1.41, "Al": 1.21, "Si": 1.11, "P": 1.07, "S": 1.05,
    "Cl": 1.02, "Ar": 1.06, "K": 2.03, "Ca": 1.76, "Sc": 1.70, "Ti": 1.60, "V": 1.53, "Cr": 1.39,
    "Mn": 1.39, "Fe": 1.32, "Co": 1.26, "Ni": 1.24, "Cu": 1.32, "Zn": 1.22, "Ga": 1.22, "Ge": 1.20,
    "As": 1.19, "Se": 1.20, "Br": 1.20, "Kr": 1.16, "Rb": 2.20, "Sr": 1.95, "Y": 1.90, "Zr": 1.75,
    "Nb": 1.64, "Mo": 1.54, "Tc": 1.47, "Ru": 1.46, "Rh": 1.42, "Pd": 1.39, "Ag": 1.45, "Cd": 1.44,
    "In": 1.42, "Sn": 1.39, "Sb": 1.39, "Te": 1.38, "I": 1.39, "Xe": 1.40, "Cs": 2.44, "Ba": 2.15,
    "La": 2.07, "Ce": 2.04, "Pr": 2.03, "Nd": 2.01, "Pm": 1.99, "Sm": 1.98, "Eu": 1.98, "Gd": 1.96,
    "Tb": 1.94, "Dy": 1.92, "Ho": 1.92, "Er": 1.89, "Tm": 1.90, "Yb": 1.87, "Lu": 1.87, "Hf": 1.75,
    "Ta": 1.70, "W": 1.62, "Re": 1.51, "Os": 1.44, "Ir": 1.41, "Pt": 1.36, "Au": 1.36, "Hg": 1.32,
    "Tl": 1.45, "Pb": 1.46, "Bi": 1.48, "Po": 1.40, "At": 1.50, "Rn": 1.50, "Fr": 2.60, "Ra": 2.21,
    "Ac": 2.15, "Th": 2.06, "Pa": 2.00, "U": 1.96, "Np": 1.90, "Pu": 1.87, "Am": 1.80, "Cm": 1.69,
}

# Jmol element colours; elements not listed are drawn in DEFAULT_COLOR.
ELEMENT_COLORS = {
    "H": "#ffffff", "He": "#d9ffff", "Li": "#cc80ff", "Be": "#c2ff00", "B": "#ffb5b5", "C": "#909090",
    "N": "#3050f8", "O": "#ff0d0d", "F": "#90e050", "Ne": "#b3e3f5", "Na": "#ab5cf2", "Mg": "#8aff00",
    "Al": "#bfa6a6", "Si": "#f0c8a0", "P": "#ff8000", "S": "#ffff30", "Cl": "#1ff01f", "Ar": "#80d1e3",
    "K": "#8f40d4", "Ca": "#3dff00", "Sc": "#e6e6e6", "Ti": "#bfc2c7", "V": "#a6a6ab", "Cr": "#8a99c7",
    "Mn": "#9c7ac7", "Fe": "#e06633", "Co": "#f090a0", "Ni": "#50d050", "Cu": "#c88033", "Zn": "#7d80b0",
    "Ga": "#c28f8f", "Ge": "#668f8f", "As": "#bd80e3", "Se": "#ffa100", "Br": "#a62929", "Kr": "#5cb8d1",
    "Rb": "#702eb0", "Sr": "#00ff00", "Y": "#94ffff", "Zr": "#94e0e0", "Nb": "#73c2c9", "Mo": "#54b5b5",
    "Tc": "#3b9e9e", "Ru": "#248f8f", "Rh": "#0a7d8c", "Pd": "#006985", "Ag": "#c0c0c0", "Cd": "#ffd98f",
    "In": "#a67573", "Sn": "#668080", "Sb": "#9e63b5", "Te": "#d47a00", "I": "#940094", "Xe": "#429eb0",
    "Cs": "#57178f", "Ba": "#00c900", "La": "#70d4ff", "Hf": "#4dc2ff", "Ta": "#4da6ff", "W": "#2194d6",
    "Re": "#267dab", "Os": "#266696", "Ir": "#175487", "Pt": "#d0d0e0", "Au": "#ffd123", "Hg": "#b8b8d0",
    "Tl": "#a6544d", "Pb": "#575961", "Bi": "#9e4fb5",
}
DEFAULT_COLOR = "#99a5a8"


def covalent_radius(symbol: str) -> float:
    """Covalent radius of ``symbol`` in angstrom.

    Raises:
        ValueError: If the element has no tabulated radius (Z > 96).
    """
    try:
        return COVALENT_RADII[symbol]
    except KeyError:
        raise ValueError(f"no covalent radius for element {symbol!r}; the viewer covers H to Cm") from None


def _ball_radius(symbol: str) -> float:
    return round(0.42 * covalent_radius(symbol) + 0.18, 4)


def find_bonds(structure: Union[Crystal, Molecule]) -> List[List[int]]:
    """Bonds drawn by the viewer, each once, as ``[i, j, n_a, n_b, n_c]``.

    Atom ``i`` bonds to atom ``j`` shifted by the lattice image ``(n_a, n_b, n_c)``
    (always ``(0, 0, 0)`` for a molecule). A bond through a periodic boundary is
    listed once, from the atom with the lower index (or, for an atom bonded to its
    own image, with the positive image).
    """
    species = structure.species
    if not species:
        raise ValueError("the structure holds no atoms")
    radii = np.array([covalent_radius(s) for s in species])
    metal = np.array([Element(s).is_metal for s in species])
    positions = np.asarray(structure.positions, dtype=float)
    if isinstance(structure, Crystal):
        lattice, pbc = np.asarray(structure.lattice.matrix, dtype=float), np.array(structure.pbc, dtype=int)
    else:
        lattice, pbc = np.eye(3), np.zeros(3, dtype=int)

    r_max = BOND_TOLERANCE * 2.0 * float(radii.max())
    centers, neighbors, images, dists = find_points_in_spheres(positions, positions, r_max, pbc, lattice)
    bonds = []
    for i, j, image, d in zip(centers, neighbors, images, dists):
        i, j, image = int(i), int(j), tuple(int(n) for n in image)
        if not (i < j or (i == j and image > (0, 0, 0))):
            continue  # keep one direction of every pair (and drop the self pair)
        if d <= MIN_BOND_LENGTH or d > BOND_TOLERANCE * (radii[i] + radii[j]):
            continue
        if metal[i] and metal[j]:
            continue
        bonds.append([i, j, *image])
    bonds.sort()
    return bonds


def scene(structure: Union[Crystal, Molecule]) -> Dict[str, Any]:
    """JSON-ready description of ``structure`` for the web viewer.

    Keys: ``atoms`` (``{"element", "position"}`` with Cartesian angstrom
    positions), ``lattice_matrix`` (the a, b, c row vectors, or ``None`` for a
    molecule), ``bonds`` (see :func:`find_bonds`) and ``styles`` (per element:
    hex ``color`` and ball ``radius`` in angstrom). The structure is only read.

    Raises:
        TypeError: If ``structure`` is not a Crystal or a Molecule.
        ValueError: If it holds no atoms or an element has no covalent radius.
    """
    if not isinstance(structure, (Crystal, Molecule)):
        raise TypeError(f"expected a Crystal or Molecule, got {type(structure).__name__}")
    bonds = find_bonds(structure)
    lattice = structure.lattice.matrix.tolist() if isinstance(structure, Crystal) else None
    return {
        "atoms": [
            {"element": s, "position": [float(x) for x in p]}
            for s, p in zip(structure.species, np.asarray(structure.positions))
        ],
        "lattice_matrix": lattice,
        "bonds": bonds,
        "styles": {
            s: {"color": ELEMENT_COLORS.get(s, DEFAULT_COLOR), "radius": _ball_radius(s)}
            for s in dict.fromkeys(structure.species)
        },
    }
