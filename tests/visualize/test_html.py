"""Tests for matsimpy.visualize.html: the self-contained page and the Jupyter view."""

import html
import json
import re
from pathlib import Path

import pytest

from matsimpy.io.vasp import read_POSCAR
from matsimpy.visualize import scene, to_html, view, write_html

FIXTURES = Path(__file__).resolve().parents[1] / "calculator" / "fixtures"
CALL = 'MatSimPyViewer(document.getElementById("matsimpy-view"), '


@pytest.fixture(scope="module")
def crystal():
    return read_POSCAR(str(FIXTURES / "vasp" / "POSCAR_Li2O"))


def test_page_carries_the_scene_for_the_viewer(crystal):
    page = to_html(crystal)
    start = page.index(CALL) + len(CALL)
    data, options = page[start:page.index(");\n</script>", start)].rsplit(", ", 1)
    assert json.loads(data.replace("<\\/", "</")) == scene(crystal)
    assert json.loads(options) == {"labels": False}


def test_page_inlines_every_script_and_loads_nothing(crystal):
    page = to_html(crystal)
    assert not re.search(r"<(script|link|img|iframe)\b[^>]*\b(src|href)=", page, flags=re.IGNORECASE)
    # three.js r147, then OrbitControls.js, then the viewer, all inline
    three, controls = page.index('const e="147"'), page.index("THREE.OrbitControls = OrbitControls")
    assert three < controls < page.index("window.MatSimPyViewer")


def test_labels_option_reaches_the_viewer(crystal):
    assert ', {"labels": true});' in to_html(crystal, labels=True)


def test_page_title_names_formula_kind_and_size(crystal):
    assert f"<title>{crystal.formula} (Crystal, {len(crystal)} atoms)</title>" in to_html(crystal)


def test_write_html_writes_the_page(crystal, tmp_path):
    path = write_html(crystal, tmp_path / "li2o.html", labels=True)
    assert path == tmp_path / "li2o.html"
    assert path.read_text(encoding="utf-8") == to_html(crystal, labels=True)


def test_view_displays_the_page_in_a_sandboxed_iframe(crystal):
    shown = view(crystal, height="300px")._repr_html_()
    match = re.fullmatch(r'<iframe srcdoc="([^"]*)" sandbox="allow-scripts" style="([^"]*)" [^>]*></iframe>', shown)
    assert match
    assert html.unescape(match.group(1)) == to_html(crystal)
    assert "width:100%;height:300px" in match.group(2)


def test_view_is_immutable(crystal):
    shown = view(crystal)
    with pytest.raises(AttributeError):
        shown._page = "<p>other</p>"
