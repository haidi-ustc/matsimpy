"""Self-contained HTML pages and Jupyter output for the structure viewer.

The page inlines three.js, its OrbitControls, the MatSimPy viewer script and the
scene JSON, so it opens offline in any browser. In Jupyter, :func:`view` returns
an object whose HTML representation is that page inside a sandboxed ``iframe``.
"""

import html
import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Union

from ..core import Crystal, Molecule
from .scene import scene

_SCRIPTS = ("vendor/three.min.js", "vendor/OrbitControls.js", "viewer.js")


@lru_cache(maxsize=None)
def _asset(name: str) -> str:
    text = resources.files(__package__).joinpath("static", name).read_text(encoding="utf-8")
    if "</script" in text.lower():
        raise ValueError(f"static/{name} contains '</script' and cannot be inlined in a page")
    return text


def _title(structure: Union[Crystal, Molecule]) -> str:
    return f"{structure.formula} ({type(structure).__name__}, {len(structure)} atoms)"


def to_html(structure: Union[Crystal, Molecule], labels: bool = False) -> str:
    """A complete, self-contained HTML page showing ``structure`` in 3D.

    The page needs no network: the JavaScript is inlined. Without WebGL it falls
    back to a 2D canvas view.

    Args:
        structure: The Crystal or Molecule to show (only read).
        labels: Show the element symbol next to each atom when the page opens.

    Raises:
        TypeError: If ``structure`` is not a Crystal or a Molecule.
        ValueError: If it holds no atoms or an element has no covalent radius.
    """
    data = json.dumps(scene(structure), separators=(",", ":")).replace("</", "<\\/")
    scripts = "\n".join(f"<script>\n{_asset(name)}\n</script>" for name in _SCRIPTS)
    options = json.dumps({"labels": bool(labels)})
    return (
        "<!DOCTYPE html>\n<html lang=\"en\"><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(_title(structure))}</title>\n"
        f"<style>\n{_asset('viewer.css')}\n</style></head>\n"
        "<body><div class=\"msp-root\" id=\"matsimpy-view\"></div>\n"
        f"{scripts}\n"
        f"<script>\nMatSimPyViewer(document.getElementById(\"matsimpy-view\"), {data}, {options});\n</script>\n"
        "</body></html>\n"
    )


def write_html(structure: Union[Crystal, Molecule], path: Union[str, Path], labels: bool = False) -> Path:
    """Write the :func:`to_html` page of ``structure`` to ``path``.

    Args:
        structure: The Crystal or Molecule to show (only read).
        path: Where to write the ``.html`` file; an existing file is replaced.
        labels: Show the element symbol next to each atom when the page opens.

    Returns:
        The path written.
    """
    path = Path(path)
    path.write_text(to_html(structure, labels=labels), encoding="utf-8")
    return path


class StructureView:
    """The viewer for one structure; Jupyter displays it through ``_repr_html_``."""

    __slots__ = ("_page", "_width", "_height")

    def __init__(self, page: str, width: str, height: str) -> None:
        self._page, self._width, self._height = page, width, height

    def __setattr__(self, name, value):
        if hasattr(self, name):
            raise AttributeError("StructureView is immutable")
        object.__setattr__(self, name, value)

    @property
    def page(self) -> str:
        """The full self-contained HTML page."""
        return self._page

    def _repr_html_(self) -> str:
        return (
            f'<iframe srcdoc="{html.escape(self._page, quote=True)}" sandbox="allow-scripts" '
            f'style="width:{html.escape(self._width)};height:{html.escape(self._height)};border:1px solid #d5dee1" '
            'title="MatSimPy structure viewer"></iframe>'
        )

    def __repr__(self) -> str:
        return f"<StructureView {len(self._page)} characters; display it in Jupyter or use write_html>"


def view(structure: Union[Crystal, Molecule], labels: bool = False, width: str = "100%", height: str = "420px") -> StructureView:
    """Show ``structure`` in a Jupyter notebook (like ``ase.visualize.view(atoms, viewer="x3d")``).

    Make it the last expression of a cell, or pass it to ``IPython.display.display``.
    Each displayed view embeds the full page, about 0.7 MB.

    Args:
        structure: The Crystal or Molecule to show (only read).
        labels: Show the element symbol next to each atom when the view opens.
        width: CSS width of the view.
        height: CSS height of the view.
    """
    return StructureView(to_html(structure, labels=labels), width, height)
