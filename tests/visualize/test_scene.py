"""Tests for matsimpy.visualize.scene: the atoms, bonds, cell and styles the viewer draws."""

from pathlib import Path

import numpy as np
import pytest

from matsimpy import Molecule
from matsimpy.calculator.gaussian.gaussian import GaussianOutput
from matsimpy.io.vasp import read_POSCAR
from matsimpy.visualize import covalent_radius, scene

FIXTURES = Path(__file__).resolve().parents[1] / "calculator" / "fixtures"


@pytest.fixture(scope="module")
def li2o():
    # 2x2x2 conventional antifluorite cell, a = 9.1609 A: 64 Li, 32 O
    return read_POSCAR(str(FIXTURES / "vasp" / "CONTCAR_Li2O"))


@pytest.fixture(scope="module")
def methane():
    return GaussianOutput(str(FIXTURES / "gaussian" / "methane.log")).final_structure


def _bond_lengths(data):
    pos = np.array([a["position"] for a in data["atoms"]])
    lattice = np.array(data["lattice_matrix"]) if data["lattice_matrix"] is not None else np.zeros((3, 3))
    return np.array([np.linalg.norm(pos[j] + np.array(img) @ lattice - pos[i]) for i, j, *img in data["bonds"]])


def test_crystal_atoms_are_cartesian_positions_and_cell_rows(li2o):
    data = scene(li2o)
    assert [a["element"] for a in data["atoms"]] == list(li2o.species)
    np.testing.assert_allclose([a["position"] for a in data["atoms"]], li2o.positions, atol=1e-12)
    np.testing.assert_allclose(data["lattice_matrix"], np.diag([9.1608989642998289] * 3), atol=1e-12)


def test_crystal_bonds_cross_periodic_boundaries_once_each(li2o):
    # antifluorite: every Li has 4 O neighbours at a*sqrt(3)/4, every O 8 Li
    data = scene(li2o)
    species = li2o.species
    assert len(data["bonds"]) == 64 * 4
    assert {(species[i], species[j]) for i, j, *_ in data["bonds"]} == {("Li", "O"), ("O", "Li")}
    counts = np.bincount([k for i, j, *_ in data["bonds"] for k in (i, j)], minlength=96)
    assert set(counts[:64]) == {4} and set(counts[64:]) == {8}
    np.testing.assert_allclose(_bond_lengths(data), 9.1608989642998289 / 2 * np.sqrt(3) / 4, atol=1e-9)
    assert any((a, b, c) != (0, 0, 0) for _, _, a, b, c in data["bonds"])


def test_bonds_skip_non_periodic_axes(li2o):
    # 16 Li at z = 0.875 each bond to 2 O across the c boundary; without pbc along c they go
    data = scene(li2o.set_pbc([True, True, False]))
    assert len(data["bonds"]) == 64 * 4 - 32
    assert all(c == 0 for *_, c in data["bonds"])


def test_metal_pairs_within_covalent_cutoff_are_not_bonded(li2o):
    li = np.array([p for s, p in zip(li2o.species, li2o.positions) if s == "Li"])
    d = np.linalg.norm(li[:, None] - li[None], axis=-1)
    assert d[d > 0].min() < 1.15 * 2 * covalent_radius("Li")  # Li-Li 2.29 A would pass the radius test
    species = li2o.species
    assert not [b for b in scene(li2o)["bonds"] if species[b[0]] == species[b[1]] == "Li"]


def test_molecule_has_no_cell_and_bonds_by_proximity(methane):
    data = scene(methane)
    assert data["lattice_matrix"] is None
    species = methane.species
    assert sorted(species[i] + species[j] for i, j, *_ in data["bonds"]) == ["CH"] * 4
    assert all((a, b, c) == (0, 0, 0) for _, _, a, b, c in data["bonds"])
    np.testing.assert_allclose(_bond_lengths(data), 0.625213 * np.sqrt(3), atol=1e-6)


def test_styles_give_each_element_its_jmol_colour_and_ball_radius(li2o):
    assert scene(li2o)["styles"] == {
        "Li": {"color": "#cc80ff", "radius": round(0.42 * 1.28 + 0.18, 4)},
        "O": {"color": "#ff0d0d", "radius": round(0.42 * 0.66 + 0.18, 4)},
    }


def test_element_without_covalent_radius_raises():
    with pytest.raises(ValueError, match="'Bk'"):
        scene(Molecule(["Bk"], [[0.0, 0.0, 0.0]]))


def test_non_structure_raises_type_error():
    with pytest.raises(TypeError, match="Crystal or Molecule"):
        scene([("Si", [0.0, 0.0, 0.0])])
